import numpy as np
import pandas as pd
from final_project.simulation import (
    SimulationConfig,
    DualDriftMonitor,
    StreamingBatchEngine,
    SimulationRunner,
)


def test_simulation_config_defaults():
    cfg = SimulationConfig()
    assert cfg.n_weeks == 8
    assert cfg.drift_start_week == 5
    assert cfg.label_delay_weeks == 2
    assert cfg.sample_decay_rate == 0.85
    assert cfg.baseline_frac == 0.30
    assert cfg.reference_frac == 0.15
    assert cfg.recent_window_weeks == 1


def test_prepare_disjoint_splits_has_zero_overlap_and_30_15_55_ratios():
    cfg = SimulationConfig(baseline_frac=0.30, reference_frac=0.15, random_state=42)
    engine = StreamingBatchEngine(cfg)

    n = 1000
    rng = np.random.RandomState(42)
    features = pd.DataFrame({
        "Monthly Charges": rng.uniform(20, 100, size=n),
        "Tenure Months": rng.randint(1, 72, size=n).astype(float),
    })
    target = pd.DataFrame({"Churn Value": np.array([0] * 730 + [1] * 270)})

    baseline, reference, population = engine.prepare_disjoint_splits(features, target)

    assert len(baseline) + len(reference) + len(population) == n
    assert abs(len(baseline) / n - 0.30) <= 0.01
    assert abs(len(reference) / n - 0.15) <= 0.01
    assert abs(len(population) / n - 0.55) <= 0.01

    base_ids = set(baseline["customer_id"])
    ref_ids = set(reference["customer_id"])
    pop_ids = set(population["customer_id"])
    assert base_ids.isdisjoint(ref_ids)
    assert base_ids.isdisjoint(pop_ids)
    assert ref_ids.isdisjoint(pop_ids)

    # Stratified class balance preserved across all 3 splits
    assert abs(baseline["Churn Value"].mean() - 0.27) < 0.03
    assert abs(reference["Churn Value"].mean() - 0.27) < 0.03
    assert abs(population["Churn Value"].mean() - 0.27) < 0.03


def test_prepare_disjoint_splits_falls_back_when_stratification_impossible():
    cfg = SimulationConfig(baseline_frac=0.30, reference_frac=0.15, random_state=42)
    engine = StreamingBatchEngine(cfg)

    features = pd.DataFrame({
        "Monthly Charges": [50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0],
        "Tenure Months": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 12.0],
    })
    # Single-class target -> cannot stratify
    target = pd.DataFrame({"Churn Value": [0] * 8})

    baseline, reference, population = engine.prepare_disjoint_splits(features, target)

    assert len(baseline) + len(reference) + len(population) == 8
    assert set(baseline["customer_id"]).isdisjoint(set(reference["customer_id"]))
    assert set(baseline["customer_id"]).isdisjoint(set(population["customer_id"]))
    assert set(reference["customer_id"]).isdisjoint(set(population["customer_id"]))


def test_dual_drift_monitor_decay_check():
    monitor = DualDriftMonitor(auc_drop_threshold=0.05)

    # Initial check before any model trained
    triggered, reason = monitor.check_decay(recent_auc=0.85, model_retrain_exists=False)
    assert triggered is True
    assert reason == "initial training"

    # Set baseline
    monitor.update_best_auc(0.90)

    # Mild drop within threshold (0.90 - 0.03 = 0.87 > 0.85) -> no decay
    triggered, reason = monitor.check_decay(recent_auc=0.87, model_retrain_exists=True)
    assert triggered is False
    assert reason == "monitoring"

    # Significant drop beyond threshold (0.90 - 0.06 = 0.84 < 0.85) -> decay triggered
    triggered, reason = monitor.check_decay(recent_auc=0.84, model_retrain_exists=True)
    assert triggered is True
    assert "performance decay" in reason


def test_streaming_batch_engine_drift_injection():
    cfg = SimulationConfig(n_weeks=3, drift_start_week=2, price_increase_mult=1.5, tenure_factor=0.5)
    engine = StreamingBatchEngine(cfg)

    features = pd.DataFrame({
        "Monthly Charges": [50.0, 100.0, 75.0, 60.0],
        "Tenure Months": [20.0, 40.0, 10.0, 30.0],
    })
    target = pd.DataFrame({"Churn Value": [0, 0, 0, 0]})

    reference, population = engine.prepare_population_and_reference(features, target)
    batches = engine.build_weekly_batches(population)
    batches = engine.inject_drift(batches)

    # Week 1 (index 0) is before drift start (drift_start_week=2)
    # Week 2 (index 1) has drift injected
    assert len(batches) == 3


def test_simulation_runner_dependency_injection():
    cfg = SimulationConfig(n_weeks=2)
    custom_monitor = DualDriftMonitor(auc_drop_threshold=0.10)
    custom_engine = StreamingBatchEngine(cfg)

    runner = SimulationRunner(
        config=cfg,
        monitor=custom_monitor,
        engine=custom_engine,
        save_artifacts=False,
        verbose=False,
    )

    assert runner.monitor is custom_monitor
    assert runner.engine is custom_engine
    assert runner.save_artifacts is False
    assert runner.verbose is False


def test_safe_roc_auc_score():
    from final_project.simulation import _safe_roc_auc_score

    # Normal 2-class case
    y_true = np.array([0, 1, 0, 1])
    preds = np.array([0.1, 0.9, 0.2, 0.8])
    assert _safe_roc_auc_score(y_true, preds) == 1.0

    # Single-class case -> None without throwing
    y_single = np.array([0, 0, 0, 0])
    assert _safe_roc_auc_score(y_single, preds) is None


def test_fit_week0_baseline_clones_and_fits_on_disjoint_baseline():
    from sklearn.linear_model import LogisticRegression

    cfg = SimulationConfig(drift_start_week=5)
    runner = SimulationRunner(config=cfg, save_artifacts=False, verbose=False)

    baseline = pd.DataFrame({
        "feat1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "Churn Value": [0, 1, 0, 1, 0, 1],
    })

    base_model = LogisticRegression()
    fitted_model = runner._fit_week0_baseline(base_model, baseline, ["feat1"])
    assert fitted_model is not base_model
    assert hasattr(fitted_model, "coef_")


def _write_synthetic_stream_dataset(data_dir, n_samples: int = 1600) -> None:
    """Create a deterministic separable synthetic telco-like dataset for simulation tests."""
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(42)
    tenure = rng.uniform(1.0, 72.0, size=n_samples)
    charges = rng.uniform(20.0, 110.0, size=n_samples)
    noise = rng.randn(n_samples)
    logits = -0.08 * tenure + 0.04 * charges - 0.5 + 0.3 * noise
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.rand(n_samples) < probs).astype(int)

    X = pd.DataFrame({
        "Tenure Months": tenure,
        "Monthly Charges": charges,
        "Noise Feature": noise,
    })
    X.to_csv(data_dir / "X_features.csv", index=False)
    pd.DataFrame({"Churn Value": y}).to_csv(data_dir / "y_target.csv", index=False)


def test_prequential_scoring_zero_leakage_live_baseline_and_non_mutation(tmp_path):
    from sklearn.linear_model import LogisticRegression

    data_dir = tmp_path / "processed"
    _write_synthetic_stream_dataset(data_dir, n_samples=1600)

    live_dir = tmp_path / "live"
    ref_dir = tmp_path / "reference"
    retrain_dir = tmp_path / "retrained"
    drift_dir = tmp_path / "drift"

    cfg = SimulationConfig(
        n_weeks=8,
        drift_start_week=5,
        label_delay_weeks=2,
        min_labels_for_retrain=50,
        baseline_frac=0.30,
        reference_frac=0.15,
        recent_window_weeks=1,
        random_state=42,
    )
    runner = SimulationRunner(
        config=cfg,
        base_model=LogisticRegression(max_iter=500),
        data_dir=data_dir,
        live_dir=live_dir,
        reference_dir=ref_dir,
        retraining_dir=retrain_dir,
        drift_dir=drift_dir,
        save_artifacts=False,
        verbose=False,
    )

    results = runner.run()
    df = results.drift_metrics

    # Eight feature weeks plus a two-week delayed-label drain period.
    assert len(df) == cfg.n_weeks + cfg.label_delay_weeks
    assert df.loc[df["week"] > cfg.n_weeks, "psi_status"].eq(
        "No new feature batch (label drain)"
    ).all()

    # Non-mutation when save_artifacts=False
    assert not live_dir.exists()
    assert not ref_dir.exists()
    assert not retrain_dir.exists()
    assert not drift_dir.exists()

    # psi_matrix returned in results
    assert results.psi_matrix is not None
    assert not results.psi_matrix.empty
    assert list(results.psi_matrix.columns) == [f"Week {w}" for w in range(1, 9)]
    assert "Monthly Charges" in results.psi_matrix.index
    assert "Tenure Months" in results.psi_matrix.index

    # Final live never-retrain AUC populated
    assert results.final_never_retrain_auc_live is not None
    assert "never_retrain_auc_live" in df.columns

    # Weeks 1-2 awaiting label release
    awaiting = df[df["week"] <= 2]
    assert (awaiting["trigger_reason"] == "awaiting label release").all()
    assert awaiting["never_retrain_auc_live"].isna().all()
    assert awaiting["retrain_model_auc_recent"].isna().all()
    assert (~awaiting["retrained"]).all()

    # No false pre-drift retrain before week 7
    pre_drift_labeled = df[df["week"] < 7]
    assert (~pre_drift_labeled["retrained"]).all()

    # Strict prequential equality: before any retrain takes effect on future batches,
    # both models are identical Week-0 clones, so even on the first retrain week itself
    # (scored BEFORE fitting), retrain_model_auc_recent == never_retrain_auc_live.
    first_retrain_week = min(results.retrained_weeks) if results.retrained_weeks else 8
    pre_effect = df[(df["week"] >= 3) & (df["week"] <= first_retrain_week)]
    for _, row in pre_effect.iterrows():
        assert row["retrain_model_auc_recent"] == row["never_retrain_auc_live"]


def test_save_artifacts_cleans_stale_week_directories(tmp_path):
    from sklearn.linear_model import LogisticRegression

    data_dir = tmp_path / "processed"
    _write_synthetic_stream_dataset(data_dir, n_samples=1600)

    live_dir = tmp_path / "live"
    ref_dir = tmp_path / "reference"
    retrain_dir = tmp_path / "retrained"
    drift_dir = tmp_path / "drift"

    # Seed stale artifacts from an older run
    (retrain_dir / "week_3").mkdir(parents=True)
    (retrain_dir / "week_3" / "metrics.json").write_text("{}")
    (retrain_dir / "week_5").mkdir(parents=True)
    (retrain_dir / "week_5" / "metrics.json").write_text("{}")
    (live_dir / "features").mkdir(parents=True)
    (live_dir / "features" / "week_99_features.csv").write_text("a,b\n1,2\n")

    cfg = SimulationConfig(
        n_weeks=8,
        drift_start_week=5,
        label_delay_weeks=2,
        min_labels_for_retrain=50,
        random_state=42,
    )
    runner = SimulationRunner(
        config=cfg,
        base_model=LogisticRegression(max_iter=500),
        data_dir=data_dir,
        live_dir=live_dir,
        reference_dir=ref_dir,
        retraining_dir=retrain_dir,
        drift_dir=drift_dir,
        save_artifacts=True,
        verbose=False,
    )

    runner.run()

    assert not (retrain_dir / "week_3").exists()
    assert not (retrain_dir / "week_5").exists()
    assert not (live_dir / "features" / "week_99_features.csv").exists()
    assert (drift_dir / "drift_metrics.csv").exists()



def test_delayed_labels_keep_predictions_made_when_features_arrived(tmp_path):
    """A later model version must not rescore an older feature batch at label time."""
    from sklearn.linear_model import LogisticRegression

    data_dir = tmp_path / "processed"
    _write_synthetic_stream_dataset(data_dir, n_samples=1600)
    live_dir = tmp_path / "live"
    cfg = SimulationConfig(
        n_weeks=4,
        label_delay_weeks=2,
        min_labels_for_retrain=10_000,  # disable retraining in this contract test
        drift_start_week=3,
        random_state=42,
    )
    runner = SimulationRunner(
        config=cfg,
        base_model=LogisticRegression(max_iter=500),
        data_dir=data_dir,
        live_dir=live_dir,
        reference_dir=tmp_path / "reference",
        retraining_dir=tmp_path / "retrained",
        drift_dir=tmp_path / "drift",
        save_artifacts=True,
        verbose=False,
    )
    results = runner.run()

    prediction_log = pd.read_csv(live_dir / "predictions" / "week_1_predictions.csv")
    released = pd.read_csv(live_dir / "labels" / "week_1_labels.csv")
    expected = prediction_log.set_index("simulation_row_id")["prediction_retrain_model"]
    actual = released.set_index("simulation_row_id")["prediction_retrain_model"]
    pd.testing.assert_series_equal(
        expected.sort_index(), actual.sort_index(), check_names=False
    )

    # Four feature weeks plus two label-drain weeks; the last feature batch's
    # labels become observable in the final timeline week.
    assert len(results.drift_metrics) == 6
    assert results.drift_metrics.iloc[-1]["week"] == 6
    assert results.drift_metrics.iloc[-1]["n_labeled"] > 0
