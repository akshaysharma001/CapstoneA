"""
train.py — Stage 3: train a baseline + advanced model, track with MLflow,
register and promote the best. Imported by Model_Development_and_Tracking.ipynb.

Run:  python -m src.train
"""
import json
import os

import joblib
import numpy as np
import mlflow
import mlflow.sklearn
import pandas as pd
from imblearn.ensemble import BalancedRandomForestClassifier
from mlflow.tracking import MlflowClient
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier

import config as cfg
from src import data_prep as dp
from src.evaluate import compute_metrics

PRODUCTION_ALIAS = "production"
REFERENCE_SAMPLE_N = 5000


# The two the brief requires; everything else is an additional candidate.
BASELINE_MODEL = "logistic_regression"
ADVANCED_MODEL = "xgboost"


def _to_dense(X):
    """HistGradientBoosting cannot take the one-hot encoder's sparse output.

    A module-level function (not a lambda) so the fitted Pipeline still pickles.
    """
    return X.toarray() if hasattr(X, "toarray") else X


def build_pipelines(numeric, categorical, scale_pos_weight):
    """Every candidate model as a FULL pipeline (preprocess + classify).

    Preprocessing lives inside the pipeline, so the fit-on-train-only guarantee from
    Stage 2 travels with the model into the registry, the API and the container.
    Every candidate handles the ~9% imbalance explicitly - by class weight, by
    scale_pos_weight, or by balanced resampling - so none of them can win by
    predicting the majority class.
    """
    def pipe(classifier, densify=False):
        steps = [("preprocess", dp.build_preprocessor(numeric, categorical))]
        if densify:
            steps.append(("densify", FunctionTransformer(_to_dense, accept_sparse=True)))
        steps.append(("classifier", classifier))
        return Pipeline(steps)

    seed = cfg.RANDOM_STATE
    return {
        # baseline (Stage 3.1): interpretable reference point
        BASELINE_MODEL: pipe(LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=seed)),
        # advanced (Stage 3.2): gradient boosting, imbalance via scale_pos_weight
        ADVANCED_MODEL: pipe(XGBClassifier(scale_pos_weight=scale_pos_weight,
                                           **cfg.XGB_PARAMS)),
        # --- additional candidates, same splits and same preprocessing ---
        "random_forest": pipe(RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=20, n_jobs=-1,
            class_weight="balanced_subsample", random_state=seed)),
        "extra_trees": pipe(ExtraTreesClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=20, n_jobs=-1,
            class_weight="balanced", random_state=seed)),
        "hist_gradient_boosting": pipe(HistGradientBoostingClassifier(
            max_iter=300, max_depth=5, learning_rate=0.1,
            class_weight="balanced", random_state=seed), densify=True),
        # a different imbalance strategy entirely: undersample the majority per tree
        "balanced_random_forest": pipe(BalancedRandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=20, n_jobs=-1,
            sampling_strategy="all", replacement=True, bootstrap=False,
            random_state=seed)),
    }


# Operating point is chosen on validation, never on test. "capacity:<rate>" is the
# rule a ward actually uses: flag at most that share of discharges, catch the most
# readmissions within it.
# Default is a capacity rule, not F1: F1 weights a missed readmission and an
# unnecessary follow-up call equally, and they are nowhere near equal in cost.
THRESHOLD_RULE = os.getenv("THRESHOLD_RULE", "capacity:0.30")


def select_threshold(y_true, proba, rule=THRESHOLD_RULE):
    """Sweep the operating point and return (threshold, rule, table of candidates)."""
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    rows = []
    n = len(y_true)
    for t in grid:
        pred = (proba >= t).astype(int)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        tn = n - tp - fp - fn
        recall = tp / (tp + fn) if tp + fn else 0.0
        precision = tp / (tp + fp) if tp + fp else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        specificity = tn / (tn + fp) if tn + fp else 0.0
        rows.append({"threshold": float(t), "recall": recall, "precision": precision,
                     "f1": f1, "youden": recall + specificity - 1,
                     "flagged_rate": (tp + fp) / n})

    if rule.startswith("capacity:"):
        cap = float(rule.split(":", 1)[1])
        eligible = [r for r in rows if r["flagged_rate"] <= cap]
        if not eligible:  # every threshold flags more than the ward can handle
            eligible = [min(rows, key=lambda r: r["flagged_rate"])]
        best = max(eligible, key=lambda r: r["recall"])
    elif rule == "youden":
        best = max(rows, key=lambda r: r["youden"])
    else:
        best = max(rows, key=lambda r: r["f1"])
    return best["threshold"], rule, rows


def _self_check_threshold():
    """A perfectly separable toy problem must land between the two clusters."""
    y = np.array([0] * 50 + [1] * 50)
    proba = np.concatenate([np.full(50, 0.10), np.full(50, 0.90)])
    t, _, _ = select_threshold(y, proba, "f1")
    assert 0.10 < t <= 0.90, t
    t_cap, _, _ = select_threshold(y, proba, "capacity:0.10")
    assert t_cap > 0.10, t_cap
    print("select_threshold self-check OK")


def train_and_log():
    """TODO (Stage 3):
    - Get splits + feature lists from src.data_prep; compute scale_pos_weight = neg / pos.
    - Build two FULL sklearn Pipelines (preprocessor + classifier):
        * LogisticRegression(class_weight='balanced')           (baseline)
        * XGBClassifier(scale_pos_weight=..., **cfg.XGB_PARAMS)  (advanced)
    - For each model: fit on train, evaluate on validation (src.evaluate.compute_metrics),
      and log params + metrics + the model to the MLflow experiment cfg.MLFLOW_EXPERIMENT.
    - Pick the best by validation ROC-AUC, evaluate on the test split, then register it
      (cfg.REGISTERED_MODEL) and promote to the 'production' alias.
    - Save artifacts: best_model.pkl, metrics.json, reference_sample.csv, input_columns.json.
    Return (best_model_name, test_metrics). Expected validation ROC-AUC ~0.65."""
    frame = dp.get_model_frame()
    X_train, X_val, X_test, y_train, y_val, y_test = dp.get_splits(frame)
    numeric, categorical = dp.get_feature_lists(frame)

    neg, pos = int((y_train == 0).sum()), int((y_train == 1).sum())
    scale_pos_weight = neg / pos
    print(f"train {len(X_train):,} rows | neg {neg:,} pos {pos:,} | "
          f"scale_pos_weight = {scale_pos_weight:.2f}")

    mlflow.set_tracking_uri(cfg.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(cfg.MLFLOW_EXPERIMENT)

    results = {}
    for name, model in build_pipelines(numeric, categorical, scale_pos_weight).items():
        with mlflow.start_run(run_name=name) as run:
            model.fit(X_train, y_train)
            val_metrics = compute_metrics(y_val, model.predict_proba(X_val)[:, 1])

            params = model.named_steps["classifier"].get_params()
            mlflow.log_params({k: v for k, v in params.items() if v is not None})
            mlflow.log_params({
                "model_type": name,
                "n_features_raw": len(numeric) + len(categorical),
                "n_train_rows": len(X_train),
                "random_state": cfg.RANDOM_STATE,
                "imbalance_handling": ("class_weight=balanced" if name == "logistic_regression"
                                       else f"scale_pos_weight={scale_pos_weight:.2f}"),
            })
            mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})
            mlflow.sklearn.log_model(model, name="model", input_example=X_train.head(3))

            results[name] = {"run_id": run.info.run_id, "model": model,
                             "val_metrics": val_metrics}
            print(f"{name:20s} val ROC-AUC {val_metrics['roc_auc']:.4f} | "
                  f"PR-AUC {val_metrics['pr_auc']:.4f} | recall {val_metrics['recall']:.4f}")

    # --- selection on validation ROC-AUC (never on accuracy, never on the test split) ---
    best_name = max(results, key=lambda k: results[k]["val_metrics"]["roc_auc"])
    best = results[best_name]
    test_metrics = compute_metrics(y_test, best["model"].predict_proba(X_test)[:, 1])
    print(f"\nselected: {best_name} (val ROC-AUC {best['val_metrics']['roc_auc']:.4f})")
    print(f"test ROC-AUC {test_metrics['roc_auc']:.4f} | recall {test_metrics['recall']:.4f}")

    threshold, rule, sweep = select_threshold(
        y_val.to_numpy(), best["model"].predict_proba(X_val)[:, 1])
    chosen = next(r for r in sweep if r["threshold"] == threshold)
    print(f"operating threshold {threshold:.2f} by rule '{rule}': "
          f"recall {chosen['recall']:.4f}, precision {chosen['precision']:.4f}, "
          f"flags {chosen['flagged_rate']:.1%} of patients")

    with mlflow.start_run(run_id=best["run_id"]):
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.log_metric("operating_threshold", threshold)
        mlflow.set_tag("threshold_rule", rule)
        mlflow.set_tag("selected_model", "true")
        mlflow.set_tag("selection_criterion", "validation roc_auc")

    # --- registry: register the selected version and move the production alias to it ---
    version = mlflow.register_model(f"runs:/{best['run_id']}/model", cfg.REGISTERED_MODEL)
    client = MlflowClient()
    client.set_registered_model_alias(cfg.REGISTERED_MODEL, PRODUCTION_ALIAS, version.version)
    client.set_model_version_tag(cfg.REGISTERED_MODEL, version.version,
                                 "val_roc_auc", best["val_metrics"]["roc_auc"])
    print(f"registered {cfg.REGISTERED_MODEL} v{version.version} -> alias '{PRODUCTION_ALIAS}'")

    # --- artifacts consumed by app.py, tests/ and src/monitoring.py ---
    joblib.dump(best["model"], cfg.ARTIFACT_DIR / "best_model.pkl")
    (cfg.ARTIFACT_DIR / "metrics.json").write_text(json.dumps({
        "best_model": best_name,
        "registered_version": version.version,
        "selection_criterion": "validation roc_auc",
        "operating_threshold": threshold,
        "threshold_rule": rule,
        "scale_pos_weight": round(scale_pos_weight, 4),
        "validation": {k: v["val_metrics"] for k, v in results.items()},
        "test": test_metrics,
    }, indent=2))
    (cfg.ARTIFACT_DIR / "threshold.json").write_text(json.dumps({
        "threshold": threshold, "rule": rule, "selected_on": "validation",
        "at_threshold": chosen, "sweep": sweep,
    }, indent=2))
    (cfg.ARTIFACT_DIR / "input_columns.json").write_text(
        json.dumps(list(X_train.columns), indent=2))
    # fixed training-distribution baseline every future batch is compared against (Stage 4.4)
    X_train.sample(min(REFERENCE_SAMPLE_N, len(X_train)), random_state=cfg.RANDOM_STATE) \
        .to_csv(cfg.ARTIFACT_DIR / "reference_sample.csv", index=False)
    print(f"artifacts written to {cfg.ARTIFACT_DIR}: best_model.pkl, metrics.json, "
          "input_columns.json, reference_sample.csv, threshold.json")

    return best_name, test_metrics


if __name__ == "__main__":
    _self_check_threshold()
    train_and_log()
