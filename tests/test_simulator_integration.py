import json
from pathlib import Path
import pandas as pd


def test_drift_metrics_csv_structure_and_values(synthetic_simulation_artifacts):
    drift_csv, _ = synthetic_simulation_artifacts
    assert drift_csv.exists(), "drift_metrics.csv should be created by the simulator"

    df = pd.read_csv(drift_csv)
    assert len(df) == 8, "Expected 8 weekly simulation records"

    expected_cols = {
        "week",
        "n_labeled",
        "psi_mean",
        "psi_max",
        "psi_status",
        "never_retrain_auc_reference",
        "never_retrain_auc_live",
        "retrain_model_auc_recent",
        "retrained",
        "trigger_reason",
    }
    assert expected_cols.issubset(set(df.columns))

    # Pre-drift weeks (1-4) should be stable
    pre_drift = df[df["week"] <= 4]
    assert (pre_drift["psi_status"] == "Stable").all()

    # Drifted weeks (5-8) should detect significant shift
    post_drift = df[df["week"] >= 5]
    assert (post_drift["psi_status"] == "Significant Shift (Drift Detected)").all()
    assert (post_drift["psi_max"] >= 0.25).all()

    # Verify no false pre-drift retrain and Week 7 triggers decay
    retrained_weeks = df.loc[df["retrained"].eq(True), "week"].tolist()
    assert all(w >= 7 for w in retrained_weeks)
    assert 7 in retrained_weeks


def test_retraining_artifacts_saved(synthetic_simulation_artifacts):
    _, retrain_dir = synthetic_simulation_artifacts
    assert retrain_dir.exists()

    # Check week 7 retraining artifacts
    week7_dir = retrain_dir / "week_7"
    assert week7_dir.exists()
    assert (week7_dir / "metrics.json").exists()
    assert (week7_dir / "model.joblib").exists()

    with open(week7_dir / "metrics.json") as f:
        metrics = json.load(f)

    assert metrics["week"] == 7
    assert "performance decay" in metrics["trigger"]
    assert metrics["sample_decay_rate"] == 0.85
    assert metrics["auc_on_recent_live"] > 0.70


def test_committed_simulation_artifacts_prequential_contract():
    """Verify regenerated simulator artifacts satisfy Spec #93 / Ticket #94 invariants."""
    drift_csv = Path("data/drift/drift_metrics.csv")
    retrain_dir = Path("models/retrained")
    assert drift_csv.exists()

    df = pd.read_csv(drift_csv)
    assert len(df) == 8
    assert "never_retrain_auc_live" in df.columns

    # No false pre-drift retrain before Week 7
    assert (~df[df["week"] < 7]["retrained"]).all()

    # Week 5 PSI jumps to Significant Shift
    w5 = df.loc[df["week"] == 5].iloc[0]
    assert w5["psi_max"] >= 0.25
    assert w5["psi_status"] == "Significant Shift (Drift Detected)"

    # Week 7 triggers performance decay
    w7 = df.loc[df["week"] == 7].iloc[0]
    assert bool(w7["retrained"]) is True
    assert "performance decay" in str(w7["trigger_reason"])

    # Strict prequential equality through Week 7 (before retrained model scores Week 8)
    for w in range(3, 8):
        row = df.loc[df["week"] == w].iloc[0]
        assert row["retrain_model_auc_recent"] == row["never_retrain_auc_live"]

    # Week 8 shows honest post-drift recovery over never-retrain live baseline
    w8 = df.loc[df["week"] == 8].iloc[0]
    assert w8["retrain_model_auc_recent"] > w8["never_retrain_auc_live"]

    # Stale week_3 and week_5 directories removed; week_7 exists with live baseline metric
    assert not (retrain_dir / "week_3").exists()
    assert not (retrain_dir / "week_5").exists()
    week7_metrics_path = retrain_dir / "week_7" / "metrics.json"
    assert week7_metrics_path.exists()
    metrics = json.loads(week7_metrics_path.read_text(encoding="utf-8"))
    assert "never_retrain_auc_live" in metrics
    assert metrics["never_retrain_auc_live"] == w7["never_retrain_auc_live"]
