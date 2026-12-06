"""Automated test suite for ChurnOps dashboard state, styling, and KPI computations."""

import numpy as np
import pandas as pd
import pytest

from final_project.domain.cost import CostMatrix
from final_project.dashboard.styles import (
    COLORS,
    CUSTOM_CSS,
    style_plotly_figure,
)
from final_project.dashboard.state import (
    load_clean_dataset,
    load_model_bundle,
    load_metadata,
    calculate_confusion_at_cutoff,
    compute_holdout_financial_impact,
)
import plotly.graph_objects as go


def test_styles_and_theme_tokens() -> None:
    """Verify theme tokens and custom CSS definitions."""
    assert "bg_dark" in COLORS
    assert "primary" in COLORS
    assert "success" in COLORS
    assert "danger" in COLORS

    assert "font-family: 'Outfit'" in CUSTOM_CSS or "Outfit" in CUSTOM_CSS
    assert "glass-card" in CUSTOM_CSS
    assert "metric-value" in CUSTOM_CSS


def test_plotly_style_helper() -> None:
    """Verify Plotly figure dark-mode styling helper."""
    fig = go.Figure(data=[go.Scatter(x=[1, 2], y=[3, 4])])
    styled_fig = style_plotly_figure(fig)
    assert styled_fig.layout.template is not None
    assert styled_fig.layout.paper_bgcolor == "rgba(17, 24, 39, 0)"



def test_load_clean_dataset(synthetic_data_paths) -> None:
    """Verify authoritative dataset loader returns valid data structures."""
    _, _, processed_dir = synthetic_data_paths
    X, y, full_df = load_clean_dataset(str(processed_dir))
    assert len(X) > 0
    assert len(y) == len(X)
    assert X.shape[1] == 27
    assert y.nunique() == 2
    assert full_df is not None


def test_load_model_bundle_and_metadata(synthetic_model_bundle_dir) -> None:
    """Verify production ModelBundle and metadata loading."""
    bundle = load_model_bundle(str(synthetic_model_bundle_dir))
    meta = load_metadata(str(synthetic_model_bundle_dir))
    assert bundle is not None
    assert bundle.metadata.algorithm in ["RandomForestClassifier", "LGBMClassifier", "XGBClassifier"]
    assert bundle.metadata.optimal_threshold > 0.0
    assert meta.get("feature_count") == 27


@pytest.mark.parametrize(
    "metadata, expected_cutoff, expected_auc, expected_features",
    [
        ({"optimal_threshold": "0.12", "holdout_roc_auc": "0.85", "features": ["Tenure Months"]},
         "0.12", "0.8500 ROC-AUC", "1 numeric"),
        ({"optimal_threshold": "broken", "holdout_roc_auc": [0.85], "features": "Tenure Months"},
         "Unavailable", "Unavailable", "Unavailable"),
    ],
)
def test_sidebar_status_handles_optional_metadata(
    tmp_path, monkeypatch, synthetic_data_paths, metadata, expected_cutoff, expected_auc, expected_features
) -> None:
    import json
    from streamlit.testing.v1 import AppTest

    monkeypatch.chdir(tmp_path)
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "metadata.json").write_text(json.dumps(metadata))
    load_metadata.clear()
    load_clean_dataset.clear()

    app = AppTest.from_string(
        "from final_project.dashboard.app import render_sidebar_status\nrender_sidebar_status()"
    ).run(timeout=10)

    assert not app.exception
    status = "\n".join(block.value for block in app.sidebar.markdown)
    assert f">{expected_cutoff}</code>" in status
    assert f">{expected_auc}</code>" in status
    assert f">{expected_features}</code>" in status
    assert "100 accounts" in status


def test_calculate_confusion_at_cutoff() -> None:
    """Verify confusion matrix and cost computation at specific cutoff."""
    y_true = np.array([1, 1, 0, 0, 1])
    y_prob = np.array([0.9, 0.4, 0.8, 0.1, 0.2])
    cost_matrix = CostMatrix(cost_fn=200.0, cost_fp=20.0)

    # Cutoff = 0.5:
    # predictions: [1, 0, 1, 0, 0]
    # TP: idx 0 (1) -> 1
    # FP: idx 2 (0) -> 1
    # FN: idx 1, 4 (1) -> 2
    # TN: idx 3 (0) -> 1
    res = calculate_confusion_at_cutoff(y_true, y_prob, cutoff=0.5, cost_matrix=cost_matrix)
    assert res["tp"] == 1
    assert res["fp"] == 1
    assert res["fn"] == 2
    assert res["tn"] == 1
    assert res["total_cost"] == (2 * 200.0) + (1 * 20.0)  # 420.0
    assert res["recall"] == pytest.approx(1 / 3)


def test_compute_holdout_financial_impact(synthetic_model_bundle_dir, synthetic_data_paths) -> None:
    """Verify holdout financial comparison matches expected business logic."""
    bundle = load_model_bundle(str(synthetic_model_bundle_dir))
    _, _, processed_dir = synthetic_data_paths
    X, y, _ = load_clean_dataset(str(processed_dir))

    from final_project.data import get_stratified_split

    _, X_test, _, y_test = get_stratified_split(X, y)

    impact = compute_holdout_financial_impact(
        bundle=bundle,
        X_test=X_test,
        y_test=y_test,
        cost_fn=200.0,
        cost_fp=20.0,
        optimal_cutoff=0.12,
    )

    assert "net_savings" in impact
    assert "pct_reduction" in impact
    assert impact["captured_delta"] >= 0
    assert impact["optimal"]["recall"] >= impact["default"]["recall"]



def test_kpi_overview_uses_observed_segments_and_holdout_size(
    tmp_path, monkeypatch, synthetic_data_paths, synthetic_model_bundle_dir
) -> None:
    from streamlit.testing.v1 import AppTest
    from final_project.dashboard.state import load_clean_dataset, load_model_bundle

    monkeypatch.chdir(tmp_path)
    _, _, processed_dir = synthetic_data_paths
    cohort_path = processed_dir / "Telco_customer_churn_cleaned.csv"
    cohort = pd.read_csv(cohort_path)
    cohort["Contract_Month-to-month"] = cohort["Churn Value"]
    cohort["Contract_Two year"] = 0
    cohort.to_csv(cohort_path, index=False)
    load_clean_dataset.clear()
    load_model_bundle.clear()

    app = AppTest.from_string(
        "from final_project.dashboard.pages.kpi_overview import render_kpi_overview_page\n"
        "render_kpi_overview_page()"
    ).run(timeout=10)

    assert not app.exception
    assert any("N=20" in caption.value for caption in app.caption)
    assert any(
        "Month-to-month: 100.0%" in block.value and "Two-year: unavailable" in block.value
        for block in app.markdown
    )



def test_model_diagnostics_reports_a_corrupt_artifact_as_unavailable(
    tmp_path, monkeypatch, synthetic_data_paths
) -> None:
    from streamlit.testing.v1 import AppTest
    from final_project.dashboard.state import load_clean_dataset, load_model_bundle

    monkeypatch.chdir(tmp_path)
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    # The pickle contains an incomplete list opcode sequence.
    (models_dir / "model.joblib").write_bytes(b"\x80\x04l.")
    load_clean_dataset.clear()
    load_model_bundle.clear()

    app = AppTest.from_string(
        "from final_project.dashboard.pages.model_diagnostics import render_model_diagnostics_page\n"
        "render_model_diagnostics_page()"
    ).run(timeout=10)

    assert not app.exception
    assert any("model artifact or cleaned dataset" in message.value.lower() for message in app.info)


def test_dashboard_reuses_the_trained_holdout_membership(
    tmp_path, monkeypatch, synthetic_data_paths, synthetic_model_bundle_dir
) -> None:
    import json

    from streamlit.testing.v1 import AppTest
    from final_project.data import load_and_split_data
    from final_project.registry import ModelBundle

    monkeypatch.chdir(tmp_path)
    features_path, target_path, _ = synthetic_data_paths
    trained_split = load_and_split_data(features_path, target_path, test_size=0.10, random_state=17)
    meta_path = synthetic_model_bundle_dir / "metadata.json"
    metadata = json.loads(meta_path.read_text())
    metadata.update(test_samples=len(trained_split.X_test), random_state=17)
    meta_path.write_text(json.dumps(metadata))
    load_model_bundle.clear()

    evaluated_rows = []
    predict_proba = ModelBundle.predict_proba

    def record_holdout(bundle, rows):
        evaluated_rows.append(rows.index.tolist())
        return predict_proba(bundle, rows)

    monkeypatch.setattr(ModelBundle, "predict_proba", record_holdout)
    for module, render in (
        ("kpi_overview", "render_kpi_overview_page"),
        ("model_diagnostics", "render_model_diagnostics_page"),
    ):
        app = AppTest.from_string(
            f"from final_project.dashboard.pages.{module} import {render}\n{render}()"
        ).run(timeout=10)
        assert not app.exception

    expected_rows = trained_split.X_test.index.tolist()
    assert evaluated_rows == [expected_rows, expected_rows]


def test_candidate_benchmarks_table_uses_the_loaded_dataset(tmp_path) -> None:
    """Verify candidate benchmark summary dataframe."""
    from final_project.dashboard.pages.model_diagnostics import get_candidate_benchmarks

    labels = [0] * 50 + [1] * 50
    pd.DataFrame({"Tenure Months": labels}).to_csv(tmp_path / "X_features.csv", index=False)
    pd.DataFrame({"Churn Value": labels}).to_csv(tmp_path / "y_target.csv", index=False)

    df = get_candidate_benchmarks(str(tmp_path))
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 6
    assert "Model" in df.columns
    assert "CV ROC-AUC" in df.columns
    assert "LightGBM" in df["Model"].values
    assert "Random Forest" in df["Model"].values
    assert "XGBoost" in df["Model"].values
    assert (df["CV ROC-AUC"] == "1.0000 ± 0.0000").all()


def test_diagnostic_curve_generators() -> None:
    """Verify Plotly figure generation for ROC, PR, Cost curve, Confusion Matrix, and Calibration."""
    from final_project.dashboard.pages.model_diagnostics import (
        generate_roc_curve,
        generate_pr_curve,
        generate_cost_curve,
        generate_confusion_matrix_heatmap,
        generate_calibration_curve,
    )

    y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7, 0.4, 0.85])

    # 1. ROC
    fig_roc = generate_roc_curve(y_true, y_prob)
    assert len(fig_roc.data) == 2
    assert "ROC" in fig_roc.layout.title.text

    # 2. PR
    fig_pr = generate_pr_curve(y_true, y_prob, optimal_cutoff=0.12)
    assert len(fig_pr.data) >= 2
    assert "Precision-Recall" in fig_pr.layout.title.text

    # 3. Cost
    fig_cost = generate_cost_curve(y_true, y_prob, cost_fn=200.0, cost_fp=20.0, optimal_cutoff=0.12)
    assert len(fig_cost.data) == 3
    assert "Cost" in fig_cost.layout.title.text

    # 4. Confusion Matrix Heatmap
    fig_cm = generate_confusion_matrix_heatmap(tp=348, fp=485, tn=550, fn=26, normalize=False)
    assert len(fig_cm.data) == 1
    assert fig_cm.data[0].type == "heatmap"

    fig_cm_norm = generate_confusion_matrix_heatmap(tp=348, fp=485, tn=550, fn=26, normalize=True)
    assert len(fig_cm_norm.data) == 1

    # 5. Calibration
    fig_calib = generate_calibration_curve(y_true, y_prob, n_bins=5)
    assert len(fig_calib.data) == 2
    assert "Calibration" in fig_calib.layout.title.text


def test_drift_monitor_components(synthetic_simulation_artifacts, synthetic_reference_and_live) -> None:
    """Verify drift timeline, PSI heatmap, and sample decay figure generators."""
    from final_project.dashboard.state import load_drift_metrics, load_feature_psi_matrix
    from final_project.dashboard.pages.drift_monitor import (
        generate_drift_timeline_chart,
        generate_psi_heatmap,
        generate_sample_decay_curve,
    )

    # 1. Timeline chart
    drift_csv, _ = synthetic_simulation_artifacts
    drift_df = load_drift_metrics(str(drift_csv))
    assert not drift_df.empty
    assert len(drift_df) == 8

    fig_timeline = generate_drift_timeline_chart(drift_df)
    assert len(fig_timeline.data) >= 3
    assert "Streaming Retraining Timeline" in fig_timeline.layout.title.text
    # Prefers never_retrain_auc_live when present
    trace_names = [t.name for t in fig_timeline.data]
    assert any("Live" in name and "Never-Retrain" in name for name in trace_names)

    # Falls back to never_retrain_auc_reference when never_retrain_auc_live is absent
    legacy_df = drift_df.drop(columns=["never_retrain_auc_live"])
    fig_legacy = generate_drift_timeline_chart(legacy_df)
    legacy_names = [t.name for t in fig_legacy.data]
    assert any("Static Ref" in name and "Never-Retrain" in name for name in legacy_names)

    # 2. Feature PSI Matrix & Heatmap
    ref_file, live_dir = synthetic_reference_and_live
    psi_matrix = load_feature_psi_matrix(ref_file, live_dir)
    assert not psi_matrix.empty
    assert psi_matrix.shape[1] == 8  # 8 weeks
    assert "Monthly Charges" in psi_matrix.index

    fig_heatmap = generate_psi_heatmap(psi_matrix)
    assert len(fig_heatmap.data) == 1
    assert fig_heatmap.data[0].type == "heatmap"

    # 3. Sample Decay curve
    fig_decay = generate_sample_decay_curve(decay_rate=0.85, n_weeks=8)
    assert len(fig_decay.data) == 1
    assert "Sample Decay" in fig_decay.layout.title.text



def test_drift_monitor_attributes_peak_psi_to_the_feature_and_week(
    tmp_path, monkeypatch, synthetic_simulation_artifacts
) -> None:
    from streamlit.testing.v1 import AppTest
    from final_project.dashboard.state import load_drift_metrics, load_feature_psi_matrix, load_retraining_logs

    monkeypatch.chdir(tmp_path)
    reference_dir = tmp_path / "data" / "reference"
    reference_dir.mkdir()
    live_dir = tmp_path / "data" / "live" / "features"
    live_dir.mkdir(parents=True)
    reference = pd.DataFrame({"Tenure Months": range(100), "Monthly Charges": range(100)})
    reference.to_csv(reference_dir / "X_reference.csv", index=False)
    reference.to_csv(live_dir / "week_1_features.csv", index=False)
    reference.assign(**{"Tenure Months": [1] * len(reference)}).to_csv(
        live_dir / "week_5_features.csv", index=False
    )
    load_drift_metrics.clear()
    load_feature_psi_matrix.clear()
    load_retraining_logs.clear()
    app = AppTest.from_string(
        "from final_project.dashboard.pages.drift_monitor import render_drift_monitor_page\n"
        "render_drift_monitor_page()"
    ).run(timeout=10)

    assert not app.exception
    peak_psi_card = next(block.value for block in app.get("html") if "Peak Feature PSI" in block.value)
    assert "Tenure Months" in peak_psi_card
    assert "Week 5" in peak_psi_card


def test_retention_triage_components(synthetic_model_bundle_dir) -> None:
    """Verify customer triage presets, scoring, risk gauge, SHAP bars, and recommendations."""
    from final_project.dashboard.pages.retention_triage import (
        CUSTOMER_PRESETS,
        get_preset_profile,
        score_customer_profile,
        generate_risk_gauge,
        generate_attribution_bar_chart,
        generate_retention_recommendations,
    )
    from final_project.explainability import explain_customer_instance
    from final_project.dashboard.state import load_model_bundle

    # 1. Presets retrieval
    assert "High Risk New Customer" in CUSTOMER_PRESETS
    assert "Loyal Long-Term Customer" in CUSTOMER_PRESETS
    high_risk_preset = get_preset_profile("High Risk New Customer")
    loyal_preset = get_preset_profile("Loyal Long-Term Customer")
    assert high_risk_preset["contract"] == "Month-to-month"
    assert loyal_preset["contract"] == "Two year"

    # 2. Score Customer Profile
    bundle = load_model_bundle(str(synthetic_model_bundle_dir))
    prob_hi, pred_hi, tier_hi, cutoff_hi, df_hi = score_customer_profile(high_risk_preset, bundle=bundle)
    assert 0.0 <= prob_hi <= 1.0
    assert prob_hi >= cutoff_hi
    assert pred_hi == 1
    assert tier_hi in ("Medium", "High")
    assert df_hi.shape == (1, 27)

    prob_lo, pred_lo, tier_lo, cutoff_lo, df_lo = score_customer_profile(loyal_preset, bundle=bundle)
    assert prob_lo < cutoff_lo
    assert pred_lo == 0
    assert tier_lo == "Low"

    # 3. Speedometer Risk Gauge
    fig_gauge_hi = generate_risk_gauge(prob_hi, threshold=cutoff_hi)
    assert len(fig_gauge_hi.data) == 1
    assert fig_gauge_hi.data[0].type == "indicator"
    assert fig_gauge_hi.data[0].value == round(prob_hi * 100, 1)

    fig_gauge_lo = generate_risk_gauge(prob_lo, threshold=cutoff_lo)
    assert fig_gauge_lo.data[0].gauge.bar.color == "#10B981"

    # 4. Explainability & Signed SHAP Attribution Chart
    explanation = explain_customer_instance(bundle.model, df_hi)
    assert len(explanation.risk_drivers) > 0
    fig_attrib = generate_attribution_bar_chart(explanation.risk_drivers, explanation.protective_factors)
    assert len(fig_attrib.data) == 1
    assert fig_attrib.data[0].type == "bar"

    # 5. Contextual Retention Recommendations
    recs = generate_retention_recommendations(high_risk_preset, explanation.risk_drivers)
    assert len(recs) >= 1
    assert any("Contract" in r["strategy"] or "Commitment" in r["strategy"] for r in recs)
    for r in recs:
        assert "priority" in r
        assert "action" in r
        assert "expected_impact" in r



@pytest.mark.parametrize(
    "cutoff, probability, expected_ranges, expected_color",
    [
        (0.30, 0.30, [(0, 30), (30, 50), (50, 100)], "#F59E0B"),
        (0.42, 0.38, [(0, 42), (42, 50), (50, 100)], "#10B981"),
        (0.42, 0.50, [(0, 42), (42, 50), (50, 100)], "#EF4444"),
        (0.50, 0.49, [(0, 50), (50, 100)], "#10B981"),
        (0.70, 0.55, [(0, 50), (50, 100)], "#EF4444"),
    ],
)
def test_risk_gauge_separates_risk_bands_from_decision_cutoff(
    cutoff, probability, expected_ranges, expected_color
) -> None:
    from final_project.dashboard.pages.retention_triage import generate_risk_gauge

    gauge = generate_risk_gauge(probability, threshold=cutoff).data[0].gauge

    assert [tuple(step.range) for step in gauge.steps] == expected_ranges
    assert gauge.bar.color == expected_color
    assert gauge.threshold.value == pytest.approx(cutoff * 100)


@pytest.mark.parametrize("absolute_uri", [False, True])
def test_missing_mlflow_database_returns_empty_without_creating_file(
    tmp_path, monkeypatch, absolute_uri
) -> None:
    from final_project.dashboard.state import load_mlflow_runs

    monkeypatch.chdir(tmp_path)
    db_path = tmp_path / "nonexistent_mlflow.db"
    db_uri = f"sqlite:///{db_path if absolute_uri else db_path.name}"

    runs_df = load_mlflow_runs(tracking_uri=db_uri)

    assert runs_df.empty
    assert not db_path.exists()


def test_experiment_hub_components() -> None:
    """Verify the parameter scatter generator and candidate box plots."""
    from final_project.dashboard.pages.experiment_hub import (
        generate_parameter_scatter,
        generate_algorithm_comparison_box,
    )

    # 2. Parameter Scatter Plot with synthetic trial data
    synthetic_trials = pd.DataFrame([
        {
            "run_id": "trial_001",
            "run_name": "trial_1_rf",
            "tags.algorithm": "random_forest",
            "tags.status": "COMPLETED",
            "metrics.cv_roc_auc": 0.845,
            "params.n_estimators": 100,
        },
        {
            "run_id": "trial_002",
            "run_name": "trial_2_xgb",
            "tags.algorithm": "xgboost",
            "tags.status": "COMPLETED",
            "metrics.cv_roc_auc": 0.852,
            "params.n_estimators": 200,
        },
    ])
    fig_scatter = generate_parameter_scatter(synthetic_trials, param_col="params.n_estimators")
    assert len(fig_scatter.data) >= 1
    assert "Hyperparameter Sensitivity" in fig_scatter.layout.title.text

    # 3. Empty scatter fallback
    fig_empty = generate_parameter_scatter(pd.DataFrame(), param_col="params.n_estimators")
    assert "No trials available" in fig_empty.layout.title.text

    # 4. Candidate Architecture Box Plot
    fig_box = generate_algorithm_comparison_box(synthetic_trials)
    assert len(fig_box.data) >= 1
    assert "Distribution" in fig_box.layout.title.text


def test_align_customer_ids_fallback_and_excel_alignment(tmp_path) -> None:
    """Verify CustomerID alignment from Excel, out-of-bounds fallback, and missing/unreadable fallback."""
    from final_project.dashboard.state import align_customer_ids

    missing_path = tmp_path / "does_not_exist.xlsx"
    assert align_customer_ids([5, 12, 99], raw_excel_path=missing_path) == [
        "HOLDOUT-0001",
        "HOLDOUT-0002",
        "HOLDOUT-0003",
    ]

    bad_excel = tmp_path / "bad.xlsx"
    pd.DataFrame({"OtherCol": ["A", "B"]}).to_excel(bad_excel, index=False)
    assert align_customer_ids([0, 1], raw_excel_path=bad_excel) == [
        "HOLDOUT-0001",
        "HOLDOUT-0002",
    ]

    good_excel = tmp_path / "telco.xlsx"
    pd.DataFrame({"CustomerID": ["1000-AAAA", "2000-BBBB", "3000-CCCC"]}).to_excel(
        good_excel, index=False
    )
    assert align_customer_ids(pd.Index([2, 0, 99, -1]), raw_excel_path=good_excel) == [
        "3000-CCCC",
        "1000-AAAA",
        "HOLDOUT-0003",
        "HOLDOUT-0004",
    ]


@pytest.mark.parametrize(
    "profile",
    [
        {
            "gender": "Female",
            "senior_citizen": "No",
            "partner": "No",
            "dependents": "No",
            "tenure_months": 2.0,
            "phone_service": "Yes",
            "multiple_lines": "No",
            "internet_service": "Fiber optic",
            "online_security": "No",
            "online_backup": "No",
            "device_protection": "No",
            "tech_support": "No",
            "streaming_tv": "Yes",
            "streaming_movies": "Yes",
            "contract": "Month-to-month",
            "paperless_billing": "Yes",
            "payment_method": "Electronic check",
            "monthly_charges": 89.5,
            "total_charges": 179.0,
            "cltv": 3200.0,
        },
        {
            "gender": "Male",
            "senior_citizen": "Yes",
            "partner": "Yes",
            "dependents": "Yes",
            "tenure_months": 64.0,
            "phone_service": "Yes",
            "multiple_lines": "Yes",
            "internet_service": "DSL",
            "online_security": "Yes",
            "online_backup": "Yes",
            "device_protection": "Yes",
            "tech_support": "Yes",
            "streaming_tv": "No",
            "streaming_movies": "No",
            "contract": "Two year",
            "paperless_billing": "No",
            "payment_method": "Credit card (automatic)",
            "monthly_charges": 54.0,
            "total_charges": 3456.0,
            "cltv": 4800.0,
        },
        {
            "gender": "Male",
            "senior_citizen": "No",
            "partner": "Yes",
            "dependents": "No",
            "tenure_months": 24.0,
            "phone_service": "Yes",
            "multiple_lines": "No",
            "internet_service": "No",
            "online_security": "No",
            "online_backup": "No",
            "device_protection": "No",
            "tech_support": "No",
            "streaming_tv": "No",
            "streaming_movies": "No",
            "contract": "One year",
            "paperless_billing": "No",
            "payment_method": "Bank transfer (automatic)",
            "monthly_charges": 20.5,
            "total_charges": 492.0,
            "cltv": 2900.0,
        },
        {
            "gender": "Female",
            "senior_citizen": "No",
            "partner": "No",
            "dependents": "Yes",
            "tenure_months": 12.0,
            "phone_service": "No",
            "multiple_lines": "No",
            "internet_service": "DSL",
            "online_security": "Yes",
            "online_backup": "No",
            "device_protection": "No",
            "tech_support": "Yes",
            "streaming_tv": "No",
            "streaming_movies": "No",
            "contract": "Month-to-month",
            "paperless_billing": "Yes",
            "payment_method": "Mailed check",
            "monthly_charges": 35.25,
            "total_charges": 423.0,
            "cltv": 2500.0,
        },
    ],
)
def test_decode_encoded_row_to_profile_roundtrip(profile) -> None:
    """Verify decoding a 27-feature encoded row restores the exact human-readable raw profile."""
    from final_project.dashboard.state import decode_encoded_row_to_profile
    from final_project.serving.adapter import encode_raw_profile

    encoded_row = encode_raw_profile(profile).iloc[0]
    decoded = decode_encoded_row_to_profile(encoded_row)
    assert decoded == profile


def test_build_and_load_scored_holdout_cohort_synthetic(
    tmp_path, synthetic_model_bundle_dir, synthetic_data_paths
) -> None:
    """Verify scored holdout cohort schema, descending sort, pos mapping, and cached loader."""
    from final_project.dashboard.state import (
        build_scored_holdout_cohort,
        load_scored_holdout_cohort,
    )
    from final_project.domain import get_risk_playbook

    _, _, processed_dir = synthetic_data_paths
    missing_excel = tmp_path / "missing.xlsx"

    load_clean_dataset.clear()
    load_model_bundle.clear()
    load_scored_holdout_cohort.clear()

    cohort_df, X_test, y_test, threshold = load_scored_holdout_cohort(
        data_dir=str(processed_dir),
        model_dir=str(synthetic_model_bundle_dir),
        raw_excel_path=str(missing_excel),
    )

    expected_cols = [
        "pos",
        "customer_id",
        "churn_prob",
        "risk_tier",
        "flagged",
        "badge_color",
        "playbook_title",
        "playbook_summary",
        "contract",
        "internet_service",
        "payment_method",
        "tenure_months",
        "monthly_charges",
        "annual_value",
        "cltv",
        "tech_support",
        "online_security",
        "actual_churn",
    ]
    assert list(cohort_df.columns) == expected_cols
    assert len(cohort_df) == len(X_test) == len(y_test)
    assert threshold == pytest.approx(0.12)
    assert cohort_df["churn_prob"].is_monotonic_decreasing
    assert set(cohort_df["pos"].tolist()) == set(range(len(X_test)))

    X_reset = X_test.reset_index(drop=True)
    y_reset = y_test.reset_index(drop=True)
    for _, row in cohort_df.iterrows():
        pos = int(row["pos"])
        pb = get_risk_playbook(row["risk_tier"])
        assert row["badge_color"] == pb.badge_color
        assert row["playbook_title"] == pb.action_title
        assert row["playbook_summary"] == pb.action_summary
        assert row["flagged"] == bool(row["churn_prob"] >= threshold)
        assert row["monthly_charges"] == pytest.approx(float(X_reset.iloc[pos]["Monthly Charges"]))
        assert row["annual_value"] == pytest.approx(round(float(row["monthly_charges"]) * 12.0, 2))
        assert row["actual_churn"] == int(y_reset.iloc[pos])

    # Direct build with same inputs matches cached loader
    bundle = load_model_bundle(str(synthetic_model_bundle_dir))
    direct = build_scored_holdout_cohort(bundle, X_test, y_test, raw_excel_path=missing_excel)
    pd.testing.assert_frame_equal(cohort_df, direct)


def test_load_scored_holdout_cohort_real_canonical_personas() -> None:
    """Verify real IBM CustomerID alignment includes canonical holdout personas when artifacts exist."""
    from pathlib import Path

    from final_project.dashboard.state import load_scored_holdout_cohort

    raw_excel = Path("data/raw/Telco_customer_churn.xlsx")
    model_path = Path("models/model.joblib")
    features_path = Path("data/processed/X_features.csv")
    if not (raw_excel.exists() and model_path.exists() and features_path.exists()):
        pytest.skip("Real dataset or production model artifact not available")

    load_clean_dataset.clear()
    load_model_bundle.clear()
    load_scored_holdout_cohort.clear()

    cohort_df, X_test, y_test, _ = load_scored_holdout_cohort()
    assert len(cohort_df) == len(X_test) == len(y_test)
    assert cohort_df["churn_prob"].is_monotonic_decreasing

    ids = set(cohort_df["customer_id"])
    for canonical_id in ("4873-ILOLJ", "2386-OWURY", "3831-YCPUO"):
        assert canonical_id in ids


def test_compute_grounded_holdout_roi_modes_bases_scaling_and_validation() -> None:
    """Verify grounded holdout ROI engine across all targeting modes, value bases, scaling, and edge cases."""
    from final_project.dashboard.state import GroundedROIResult, compute_grounded_holdout_roi

    cohort_df = pd.DataFrame(
        [
            {"risk_tier": "High", "churn_prob": 0.80, "annual_value": 1000.0, "cltv": 4000.0},
            {"risk_tier": "High", "churn_prob": 0.60, "annual_value": 500.0, "cltv": 3000.0},
            {"risk_tier": "Medium", "churn_prob": 0.20, "annual_value": 600.0, "cltv": 2000.0},
            {"risk_tier": "Low", "churn_prob": 0.05, "annual_value": 800.0, "cltv": 5000.0},
        ]
    )

    # 1. high_only + annualized_revenue (default offer_cost=$20, save_rate=0.35, unscaled)
    res_high = compute_grounded_holdout_roi(cohort_df)
    assert isinstance(res_high, GroundedROIResult)
    assert res_high.targeting_mode == "high_only"
    assert res_high.value_basis == "annualized_revenue"
    assert res_high.holdout_size == 4
    assert res_high.scale_factor == pytest.approx(1.0)
    assert res_high.targeted_count == 2
    assert res_high.expected_churners_reached == pytest.approx(1.40)
    assert res_high.expected_saves == pytest.approx(0.49)
    assert res_high.gross_value_protected == pytest.approx(385.0)
    assert res_high.campaign_cost == pytest.approx(40.0)
    assert res_high.net_value_protected == pytest.approx(345.0)
    assert res_high.net_roi_pct == pytest.approx(862.5)
    assert res_high.gross_return_multiple == pytest.approx(9.625)

    # 2. high_and_medium + cltv
    res_med = compute_grounded_holdout_roi(
        cohort_df,
        targeting_mode="high_and_medium",
        value_basis="cltv",
    )
    assert res_med.targeted_count == 3
    assert res_med.expected_churners_reached == pytest.approx(1.60)
    assert res_med.expected_saves == pytest.approx(0.56)
    assert res_med.gross_value_protected == pytest.approx(1890.0)
    assert res_med.campaign_cost == pytest.approx(60.0)
    assert res_med.net_value_protected == pytest.approx(1830.0)
    assert res_med.net_roi_pct == pytest.approx(3050.0)
    assert res_med.gross_return_multiple == pytest.approx(31.5)

    # 3. top_k + scale_full_base=True (x5.0)
    res_topk = compute_grounded_holdout_roi(
        cohort_df,
        targeting_mode="top_k",
        top_k=1,
        scale_full_base=True,
        full_base_multiplier=5.0,
    )
    assert res_topk.scale_factor == pytest.approx(5.0)
    assert res_topk.targeted_count == 5
    assert res_topk.expected_churners_reached == pytest.approx(4.0)
    assert res_topk.expected_saves == pytest.approx(1.4)
    assert res_topk.gross_value_protected == pytest.approx(1400.0)
    assert res_topk.campaign_cost == pytest.approx(100.0)
    assert res_topk.net_value_protected == pytest.approx(1300.0)
    assert res_topk.net_roi_pct == pytest.approx(1300.0)
    assert res_topk.gross_return_multiple == pytest.approx(14.0)

    # 4. Zero-targeted edge case
    low_only = cohort_df[cohort_df["risk_tier"] == "Low"]
    res_zero = compute_grounded_holdout_roi(low_only, targeting_mode="high_only")
    assert res_zero.targeted_count == 0
    assert res_zero.expected_churners_reached == 0.0
    assert res_zero.expected_saves == 0.0
    assert res_zero.gross_value_protected == 0.0
    assert res_zero.campaign_cost == 0.0
    assert res_zero.net_value_protected == 0.0
    assert res_zero.net_roi_pct == 0.0
    assert res_zero.gross_return_multiple == 0.0

    # 5. Validation guards
    with pytest.raises(ValueError, match="save_rate"):
        compute_grounded_holdout_roi(cohort_df, save_rate=1.5)
    with pytest.raises(ValueError, match="offer_cost"):
        compute_grounded_holdout_roi(cohort_df, offer_cost=-5.0)
    with pytest.raises(ValueError, match="targeting_mode"):
        compute_grounded_holdout_roi(cohort_df, targeting_mode="all")
    with pytest.raises(ValueError, match="value_basis"):
        compute_grounded_holdout_roi(cohort_df, value_basis="monthly")
    with pytest.raises(ValueError, match="top_k"):
        compute_grounded_holdout_roi(cohort_df, targeting_mode="top_k", top_k=None)




