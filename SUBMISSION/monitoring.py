"""
monitoring.py — Stage 4.4: data + prediction drift monitoring.
Compares a production 'current' batch against the saved training reference.

Run:  python -m src.monitoring
"""
import json

import joblib
import numpy as np
import pandas as pd
from evidently import Dataset, Report
from evidently.presets import DataDriftPreset

import config as cfg

PSI_BINS = 10


def population_stability_index(reference, current, bins=PSI_BINS):
    """PSI between two score distributions, binned on reference quantiles.

    PSI = sum over bins of (current% - reference%) * ln(current% / reference%).
    Convention: < 0.1 no shift, 0.1-0.2 moderate, > 0.2 significant.
    """
    reference, current = np.asarray(reference), np.asarray(current)
    # quantile edges from the reference so each reference bin holds ~1/bins of the mass
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf

    ref_share = np.histogram(reference, bins=edges)[0] / len(reference)
    cur_share = np.histogram(current, bins=edges)[0] / len(current)

    # an empty bin would make the log blow up; floor both shares instead
    eps = 1e-6
    ref_share = np.clip(ref_share, eps, None)
    cur_share = np.clip(cur_share, eps, None)

    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def run_monitoring():
    """TODO (Stage 4.4):
    - Load artifacts/reference_sample.csv (training baseline) and artifacts/current_batch.csv.
    - Feature drift: run Evidently DataDriftPreset(reference vs current) and save drift_report.html;
      read number_of_drifted_columns / number_of_columns / dataset_drift.
    - Prediction drift: load artifacts/best_model.pkl and compute the PSI between the reference and
      current predicted probabilities.
    - Write artifacts/drift_summary.json and return the summary dict.
    Expected (reference run): ~6/39 features drifted, dataset_drift False, prediction PSI ~0.46."""
    reference = pd.read_csv(cfg.ARTIFACT_DIR / "reference_sample.csv")
    current = pd.read_csv(cfg.ARTIFACT_DIR / "current_batch.csv")
    print(f"reference {reference.shape} vs current {current.shape}")

    # --- 4.4.1 feature drift (Evidently) ---
    snapshot = Report([DataDriftPreset()]).run(
        current_data=Dataset.from_pandas(current),
        reference_data=Dataset.from_pandas(reference))
    snapshot.save_html(str(cfg.ARTIFACT_DIR / "drift_report.html"))

    drifted_columns = []
    count, share = 0, 0.0
    drift_share_threshold = 0.5          # Evidently's own default; overridden from the metric config below
    for metric in snapshot.dict()["metrics"]:
        name, conf, value = metric["metric_name"], metric["config"], metric["value"]
        if name.startswith("DriftedColumnsCount"):
            count, share = int(value["count"]), float(value["share"])
            drift_share_threshold = float(conf.get("drift_share", 0.5))
        elif name.startswith("ValueDrift"):
            # distance methods flag drift ABOVE the threshold; p-value methods BELOW it
            is_p_value = "p_value" in conf["method"]
            drifted = value < conf["threshold"] if is_p_value else value > conf["threshold"]
            if drifted:
                drifted_columns.append({"column": conf["column"], "method": conf["method"],
                                        "score": round(float(value), 4),
                                        "threshold": conf["threshold"]})

    # Evidently flags DATASET drift only when the drifted share exceeds drift_share (0.5)
    dataset_drift = share > drift_share_threshold

    # --- 4.4.2 prediction drift (PSI on model scores) ---
    model = joblib.load(cfg.ARTIFACT_DIR / "best_model.pkl")
    columns = json.loads((cfg.ARTIFACT_DIR / "input_columns.json").read_text())
    ref_scores = model.predict_proba(reference[columns])[:, 1]
    cur_scores = model.predict_proba(current[columns])[:, 1]
    psi = population_stability_index(ref_scores, cur_scores)

    summary = {
        "n_reference_rows": len(reference),
        "n_current_rows": len(current),
        "number_of_columns": reference.shape[1],
        "number_of_drifted_columns": count,
        "share_drifted": round(share, 4),
        "drift_share_threshold": drift_share_threshold,
        "dataset_drift": bool(dataset_drift),
        "drifted_columns": sorted(drifted_columns, key=lambda c: -c["score"]),
        "prediction_psi": round(psi, 4),
        "reference_mean_score": round(float(ref_scores.mean()), 4),
        "current_mean_score": round(float(cur_scores.mean()), 4),
    }
    (cfg.ARTIFACT_DIR / "drift_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"feature drift   : {count}/{reference.shape[1]} columns drifted "
          f"(share {share:.4f}), dataset_drift={dataset_drift}")
    print(f"  drifted: {', '.join(c['column'] for c in summary['drifted_columns'])}")
    print(f"prediction drift: PSI {psi:.4f} "
          f"(mean score {ref_scores.mean():.4f} -> {cur_scores.mean():.4f})")
    print(f"wrote {cfg.ARTIFACT_DIR / 'drift_summary.json'} and drift_report.html")
    return summary


if __name__ == "__main__":
    run_monitoring()
