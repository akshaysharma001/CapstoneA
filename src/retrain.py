"""
retrain.py (STARTER) — Stage 4.5: multi-signal retraining trigger + workflow.

Run:  python -m src.retrain
"""
import json
from datetime import datetime, timezone

import config as cfg

PSI_THRESHOLD = 0.20            # representative example for instruction
DRIFT_SHARE_THRESHOLD = 0.30   # representative example for instruction


def decide(summary):
    """TODO: return a list of human-readable reasons if any trigger fires —
    prediction_psi > PSI_THRESHOLD, share_drifted > DRIFT_SHARE_THRESHOLD, or dataset_drift is True.
    An empty list means no retraining is needed."""
    reasons = []
    psi = summary.get("prediction_psi", 0.0)
    share = summary.get("share_drifted", 0.0)

    if psi > PSI_THRESHOLD:
        reasons.append(f"prediction drift: PSI {psi:.4f} > {PSI_THRESHOLD} "
                       f"(model output distribution has shifted significantly)")
    if share > DRIFT_SHARE_THRESHOLD:
        reasons.append(f"feature drift: {share:.2%} of columns drifted > "
                       f"{DRIFT_SHARE_THRESHOLD:.0%}")
    if summary.get("dataset_drift"):
        reasons.append("Evidently flagged dataset-level drift")
    return reasons


def run_retraining_workflow(summary=None, scenario="monitored_batch"):
    """TODO (Stage 4.5): read artifacts/drift_summary.json; if decide() returns reasons, retrain
    (call src.train.train_and_log, which registers + promotes a new version) and record
    artifacts/retraining_decision.json with the reasons + new metrics. Return the decision dict.
    In production the retrain would use freshly LABELLED data; here it re-runs the pipeline to
    demonstrate the automated workflow + versioning.

    summary defaults to artifacts/drift_summary.json; passing one explicitly lets the
    operations notebook exercise the firing path as a labelled drill (scenario)."""
    if summary is None:
        summary = json.loads((cfg.ARTIFACT_DIR / "drift_summary.json").read_text())
    reasons = decide(summary)

    decision = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scenario": scenario,
        "signals": {
            "prediction_psi": summary.get("prediction_psi"),
            "share_drifted": summary.get("share_drifted"),
            "dataset_drift": summary.get("dataset_drift"),
        },
        "thresholds": {"prediction_psi": PSI_THRESHOLD,
                       "share_drifted": DRIFT_SHARE_THRESHOLD,
                       "dataset_drift": True},
        "retrain": bool(reasons),
        "reasons": reasons,
    }

    if reasons:
        print("RETRAIN triggered:")
        for reason in reasons:
            print(f"  - {reason}")
        # imported here so a no-trigger run never pays for the training imports
        from src.train import train_and_log
        best_name, test_metrics = train_and_log()
        decision["retrained_model"] = best_name
        decision["new_test_metrics"] = test_metrics
        decision["registered_version"] = json.loads(
            (cfg.ARTIFACT_DIR / "metrics.json").read_text())["registered_version"]
        print(f"\nretrained {best_name}; registered version "
              f"{decision['registered_version']} now holds the 'production' alias")
    else:
        decision["action"] = "no retraining needed — all signals within thresholds"
        print("no trigger fired; model left in place")

    (cfg.ARTIFACT_DIR / "retraining_decision.json").write_text(json.dumps(decision, indent=2))
    print(f"wrote {cfg.ARTIFACT_DIR / 'retraining_decision.json'}")
    return decision


def _self_check():
    """Trigger logic is the one branch worth asserting: it decides whether to retrain."""
    assert decide({"prediction_psi": 0.05, "share_drifted": 0.1, "dataset_drift": False}) == []
    assert len(decide({"prediction_psi": 0.46, "share_drifted": 0.15,
                       "dataset_drift": False})) == 1
    assert len(decide({"prediction_psi": 0.46, "share_drifted": 0.55,
                       "dataset_drift": True})) == 3
    print("decide() self-check passed")


if __name__ == "__main__":
    _self_check()
    run_retraining_workflow()
