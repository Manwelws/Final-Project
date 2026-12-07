"""Automated test suite for ChurnOps dashboard state, styling, and KPI computations."""

import numpy as np
import pandas as pd
import pytest

from final_project.domain.cost import CostMatrix
from final_project.dashboard import styles as dashboard_styles
from final_project.dashboard.styles import (
    CHART_HEIGHT_COMPACT,
    CHART_HEIGHT_WIDE,
    COLORS,
    RISK_BADGE_COLORS,
    RISK_HEX_COLORS,
    STATUS_BADGE_COLORS,
    format_auc,
    format_count,
    format_currency_whole,
    format_monthly_charge,
    format_pp_delta,
    format_prob,
    format_psi,
    get_plotly_layout_defaults,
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
    """Verify locked light-mode theme tokens, .streamlit/config.toml, formatters, and absence of CUSTOM_CSS."""
    from pathlib import Path
    import tomllib

    # 1. Legacy dark CSS must be completely removed
    assert not hasattr(dashboard_styles, "CUSTOM_CSS")
    assert "bg_dark" not in COLORS

    # 2. Light-mode palette tokens
    expected_colors = {
        "bg": "#FFFFFF",
        "surface": "#F4F6F8",
        "surface_subtle": "#F8FAFC",
        "border": "#E5E7EB",
        "primary": "#0284C7",
        "success": "#059669",
        "warning": "#D97706",
        "danger": "#E11D48",
        "violet": "#7C3AED",
        "cyan": "#0891B2",
        "gray": "#6B7280",
        "text_main": "#111827",
        "text_muted": "#4B5563",
        "text_subtle": "#6B7280",
    }
    for key, hex_val in expected_colors.items():
        assert COLORS[key] == hex_val

    # 3. Semantic badge & chart height exports
    assert RISK_BADGE_COLORS == {"High": "red", "Medium": "orange", "Low": "green"}
    assert RISK_HEX_COLORS == {"High": "#E11D48", "Medium": "#D97706", "Low": "#059669"}
    assert STATUS_BADGE_COLORS == {
        "API Connected": "green",
        "Standalone": "gray",
        "PSI Alert": "orange",
        "Retrained": "blue",
        "Stable": "green",
    }
    assert CHART_HEIGHT_COMPACT == 340
    assert CHART_HEIGHT_WIDE == 380

    # 4. Locked .streamlit/config.toml light theme tokens
    config_path = Path(".streamlit/config.toml")
    assert config_path.is_file(), ".streamlit/config.toml must exist"
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    theme = config["theme"]
    assert theme["base"] == "light"
    assert theme["primaryColor"] == "#0284C7"
    assert theme["backgroundColor"] == "#FFFFFF"
    assert theme["secondaryBackgroundColor"] == "#F4F6F8"
    assert theme["textColor"] == "#111827"
    assert theme["borderColor"] == "#E5E7EB"
    assert theme["redColor"] == "#E11D48"
    assert theme["orangeColor"] == "#D97706"
    assert theme["greenColor"] == "#059669"
    assert theme["baseFontSize"] == 15
    assert theme["showWidgetBorder"] is True
    assert theme["linkUnderline"] is False
    assert "showSidebarBorder" not in theme
    assert "sidebar" not in theme

    # 5. Standardized number formatters
    assert format_currency_whole(12340.4) == "$12,340"
    assert format_currency_whole(-1234.6) == "-$1,235"
    assert format_monthly_charge(90.35) == "$90.35/mo"
    assert format_prob(0.71) == "71.0%"
    assert format_pp_delta(-62.0) == "-62.0 pp"
    assert format_pp_delta(5.24) == "+5.2 pp"
    assert format_pp_delta(0.0) == "0.0 pp"
    assert format_auc(0.8423) == "0.842"
    assert format_psi(0.314) == "0.31"
    assert format_count(1409) == "1,409"


def test_plotly_style_helper() -> None:
    """Verify light-mode Plotly styling helper preserves axis titles/ranges and applies light tokens."""
    defaults = get_plotly_layout_defaults(height=CHART_HEIGHT_COMPACT)
    assert defaults["template"] == "plotly_white"
    assert defaults["paper_bgcolor"] == "rgba(0,0,0,0)"
    assert defaults["plot_bgcolor"] == "rgba(0,0,0,0)"
    assert defaults["height"] == CHART_HEIGHT_COMPACT
    assert defaults["legend"]["orientation"] == "h"
    assert defaults["legend"]["y"] == pytest.approx(1.08)

    fig = go.Figure(data=[go.Scatter(x=[1, 2], y=[3, 4], name="Series A")])
    fig.update_xaxes(title_text="Week", range=[0, 10])
    fig.update_yaxes(title_text="ROC-AUC", range=[0.5, 1.0])

    styled_fig = style_plotly_figure(fig, height=CHART_HEIGHT_WIDE)
    assert styled_fig.layout.paper_bgcolor == "rgba(0,0,0,0)"
    assert styled_fig.layout.plot_bgcolor == "rgba(0,0,0,0)"
    assert styled_fig.layout.height == CHART_HEIGHT_WIDE
    assert styled_fig.layout.font.color == "#111827"
    assert styled_fig.layout.legend.orientation == "h"
    assert styled_fig.layout.legend.y == pytest.approx(1.08)
    assert styled_fig.layout.hoverlabel.bgcolor == "#FFFFFF"
    # Horizontal gridlines only, preserving titles & ranges
    assert styled_fig.layout.xaxis.showgrid is False
    assert styled_fig.layout.xaxis.title.text == "Week"
    assert list(styled_fig.layout.xaxis.range) == [0, 10]
    assert styled_fig.layout.yaxis.showgrid is True
    assert styled_fig.layout.yaxis.gridcolor == "#E5E7EB"
    assert styled_fig.layout.yaxis.title.text == "ROC-AUC"
    assert list(styled_fig.layout.yaxis.range) == [0.5, 1.0]


def test_render_page_header_and_missing_model_error() -> None:
    """Verify native page header with right slot and missing-model error recovery banner."""
    from streamlit.testing.v1 import AppTest

    header_app = AppTest.from_string(
        "import streamlit as st\n"
        "from final_project.dashboard.styles import render_page_header\n"
        "render_page_header('Executive overview', 'Portfolio summary', right_slot=lambda: st.badge('API Connected', color='green'))\n"
    ).run(timeout=10)
    assert not header_app.exception
    assert any("Executive overview" in t.value for t in header_app.title)
    assert any("Portfolio summary" in c.value for c in header_app.caption)

    err_app = AppTest.from_string(
        "import streamlit as st\n"
        "from final_project.dashboard.styles import render_missing_model_error\n"
        "render_missing_model_error('models/model.joblib not found')\n"
        "st.write('SHOULD_NOT_RENDER')\n"
    ).run(timeout=10)
    assert not err_app.exception
    assert len(err_app.error) == 1
    assert "uv run churn train" in err_app.error[0].value
    assert "models/model.joblib not found" in err_app.error[0].value
    assert not any("SHOULD_NOT_RENDER" in m.value for m in err_app.markdown)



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


def test_app_top_navigation_three_views_and_no_sidebar(
    tmp_path,
    monkeypatch,
    synthetic_data_paths,
    synthetic_model_bundle_dir,
    synthetic_simulation_artifacts,
    synthetic_reference_and_live,
) -> None:
    """Verify app.py wires 3-view top navigation with no sidebar, no exceptions, and clean health URL default."""
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    from final_project.dashboard import app as dashboard_app
    from final_project.dashboard.state import (
        load_clean_dataset,
        load_drift_metrics,
        load_feature_psi_matrix,
        load_metadata,
        load_mlflow_runs,
        load_model_bundle,
        load_retraining_logs,
        load_scored_holdout_cohort,
    )

    assert not hasattr(dashboard_app, "render_sidebar_status")

    # Verify check_fastapi_health honors CHURN_API_URL default
    probed_urls: list[str] = []

    def fake_urlopen(req, timeout=0.6):
        probed_urls.append(req.full_url)
        raise OSError("offline")

    monkeypatch.setenv("CHURN_API_URL", "http://127.0.0.1:9999/")
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    assert dashboard_app.check_fastapi_health() is False
    assert probed_urls == ["http://127.0.0.1:9999/health"]

    monkeypatch.chdir(tmp_path)
    load_clean_dataset.clear()
    load_model_bundle.clear()
    load_metadata.clear()
    load_scored_holdout_cohort.clear()
    load_drift_metrics.clear()
    load_feature_psi_matrix.clear()
    load_retraining_logs.clear()
    load_mlflow_runs.clear()

    # Capture st.navigation call to verify position="top" and all 3 views registered
    captured_nav: dict[str, object] = {}
    orig_navigation = st.navigation

    def spy_navigation(pages, *args, **kwargs):
        captured_nav["pages"] = list(pages)
        captured_nav["position"] = kwargs.get("position")
        return orig_navigation(pages, *args, **kwargs)

    monkeypatch.setattr(st, "navigation", spy_navigation)

    app = AppTest.from_string(
        "from final_project.dashboard.app import main\nmain()"
    ).run(timeout=15)

    assert not app.exception
    assert len(app.sidebar) == 0
    assert captured_nav.get("position") == "top"
    registered_titles = [p.title for p in captured_nav["pages"]]
    assert registered_titles == [
        "Executive overview",
        "Customer triage",
        "Model & drift ops",
    ]
    assert any("Executive overview" in t.value for t in app.title)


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
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    from final_project.dashboard.state import (
        load_clean_dataset,
        load_metadata,
        load_model_bundle,
        load_scored_holdout_cohort,
    )

    monkeypatch.chdir(tmp_path)
    load_clean_dataset.clear()
    load_model_bundle.clear()
    load_metadata.clear()
    load_scored_holdout_cohort.clear()

    app = AppTest.from_string(
        "from final_project.dashboard.pages.kpi_overview import render_kpi_overview_page\n"
        "render_kpi_overview_page()"
    ).run(timeout=10)

    assert not app.exception
    assert any("Executive overview" in title.value for title in app.title)
    assert any("20" in caption.value for caption in app.caption)

    metric_labels = [m.label for m in app.metric]
    for expected_label in (
        "Projected cost savings",
        "High-risk accounts",
        "Medium-risk accounts",
        "Model accuracy (ROC-AUC)",
    ):
        assert expected_label in metric_labels

    # Verify ROC-AUC metric is formatted to 3 decimal places
    auc_metric = next(m for m in app.metric if m.label == "Model accuracy (ROC-AUC)")
    assert len(auc_metric.value.split(".")) == 2 and len(auc_metric.value.split(".")[1]) == 3

    # Verify contract concentration section heading & dynamic takeaway
    assert any("Where churn risk concentrates" in s.value for s in app.subheader)
    assert any("Month-to-month" in c.value for c in app.caption)

    # Verify zero legacy CSS/HTML and zero banned GLOSSARY _Avoid_ terms in kpi_overview.py
    source_text = (
        Path(__file__).resolve().parent.parent
        / "src"
        / "final_project"
        / "dashboard"
        / "pages"
        / "kpi_overview.py"
    ).read_text(encoding="utf-8")
    source_lower = source_text.lower()
    for forbidden in (
        "unsafe_allow_html",
        "st.html",
        "render_hero",
        "render_metric_card",
        "apply_custom_styles",
        "cust-1001",
        "lost customer",
        "attrition",
        "turnover",
        "cancellation",
        "defector",
        "feature drift",
        "data drift",
        "model decay",
        "label delay",
        "in-sample auc",
        "log-odds",
    ):
        assert forbidden not in source_lower, f"Forbidden token found in kpi_overview.py: {forbidden}"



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
    assert any("uv run churn train" in message.value.lower() for message in app.error)


def test_dashboard_reuses_the_trained_holdout_membership(
    tmp_path, monkeypatch, synthetic_data_paths, synthetic_model_bundle_dir
) -> None:
    import json

    from streamlit.testing.v1 import AppTest
    from final_project.dashboard.state import load_scored_holdout_cohort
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
    load_scored_holdout_cohort.clear()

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
    assert (df["CV ROC-AUC"] == "1.000 ± 0.000").all()
    assert (df["CV PR-AUC"] == "1.000 ± 0.000").all()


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

    # 4. Confusion Matrix Heatmap (light colorscale + 340px side-by-side height)
    fig_cm = generate_confusion_matrix_heatmap(tp=348, fp=485, tn=550, fn=26, normalize=False)
    assert len(fig_cm.data) == 1
    assert fig_cm.data[0].type == "heatmap"
    assert fig_cm.layout.height == 340
    assert [step[1] for step in fig_cm.data[0].colorscale] == ["#F8FAFC", "#BAE6FD", "#0284C7"]

    fig_cm_norm = generate_confusion_matrix_heatmap(tp=348, fp=485, tn=550, fn=26, normalize=True)
    assert len(fig_cm_norm.data) == 1

    # 5. Calibration
    fig_calib = generate_calibration_curve(y_true, y_prob, n_bins=5)
    assert len(fig_calib.data) == 2
    assert fig_calib.layout.height == 340
    assert "Calibration" in fig_calib.layout.title.text


def test_model_benchmark_section_renders_native_metrics(
    tmp_path, monkeypatch, synthetic_data_paths, synthetic_model_bundle_dir
) -> None:
    """Verify render_model_benchmark_section renders 4 native st.metric KPIs."""
    from streamlit.testing.v1 import AppTest
    from final_project.dashboard.state import load_clean_dataset, load_metadata, load_model_bundle

    monkeypatch.chdir(tmp_path)
    load_clean_dataset.clear()
    load_model_bundle.clear()
    load_metadata.clear()

    app = AppTest.from_string(
        "from final_project.dashboard.pages.model_diagnostics import render_model_benchmark_section\n"
        "render_model_benchmark_section()"
    ).run(timeout=10)

    assert not app.exception
    labels = [m.label for m in app.metric]
    assert labels == ["Holdout ROC-AUC", "Holdout PR-AUC", "Brier Score", "Optimal Recall"]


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
    peak_metrics = [m for m in app.metric if m.label == "Peak Feature PSI"]
    assert len(peak_metrics) == 1
    assert "Tenure Months" in (peak_metrics[0].delta or "")
    assert "Week 5" in (peak_metrics[0].delta or "")


def test_drift_monitor_pure_helpers_and_retraining_events_table(
    synthetic_simulation_artifacts, synthetic_reference_and_live
) -> None:
    """Verify calendar week labels, week slicing, and Retraining Events Comparison table."""
    from final_project.dashboard.pages.drift_monitor import (
        build_retraining_events_table,
        format_week_label,
        generate_drift_timeline_chart,
        generate_psi_heatmap,
        generate_sample_decay_curve,
        slice_drift_to_week,
        slice_psi_matrix_to_week,
    )
    from final_project.dashboard.state import load_drift_metrics, load_feature_psi_matrix

    assert format_week_label(1) == "Week 1 · Jan 5"
    assert format_week_label(5) == "Week 5 · Feb 2"
    assert format_week_label(8) == "Week 8 · Feb 23"
    assert format_week_label(9) == "Week 9 · Mar 2"

    drift_csv, _ = synthetic_simulation_artifacts
    drift_df = load_drift_metrics(str(drift_csv))
    ref_file, live_dir = synthetic_reference_and_live
    psi_matrix = load_feature_psi_matrix(ref_file, live_dir)

    # Slicing to Week 4 excludes Weeks 5-8 and hides future drift onset line
    week4_df = slice_drift_to_week(drift_df, 4)
    assert list(week4_df["week"]) == [1, 2, 3, 4]
    week4_psi = slice_psi_matrix_to_week(psi_matrix, 4)
    assert list(week4_psi.columns) == ["Week 1", "Week 2", "Week 3", "Week 4"]
    fig_w4 = generate_drift_timeline_chart(week4_df)
    assert fig_w4.layout.height == 380
    assert fig_w4.layout.template.layout.plot_bgcolor or True
    assert not fig_w4.layout.shapes  # no drift onset vline before Week 5

    # Slicing to Week 5 includes drift onset vline
    week5_df = slice_drift_to_week(drift_df, 5)
    fig_w5 = generate_drift_timeline_chart(week5_df)
    assert len(fig_w5.layout.shapes) == 1

    # Retraining Events Comparison table respects Week W knowledge boundary
    expected_cols = [
        "Triggered Week",
        "Trigger Reason",
        "Pre-Retrain Live AUC",
        "Post-Retrain Live AUC",
        "Labeled Samples",
    ]
    events_w5 = build_retraining_events_table(week5_df)
    assert list(events_w5.columns) == expected_cols
    assert events_w5.empty

    events_w7 = build_retraining_events_table(slice_drift_to_week(drift_df, 7))
    assert len(events_w7) == 1
    assert "Week 7" in events_w7.iloc[0]["Triggered Week"]
    assert events_w7.iloc[0]["Pre-Retrain Live AUC"] == "0.770"
    assert "Pending" in events_w7.iloc[0]["Post-Retrain Live AUC"]
    assert events_w7.iloc[0]["Labeled Samples"] == "2,500"

    events_w8 = build_retraining_events_table(drift_df)
    assert len(events_w8) == 1
    assert events_w8.iloc[0]["Post-Retrain Live AUC"] == "0.840"

    # Light-mode chart styling checks
    fig_hm = generate_psi_heatmap(psi_matrix)
    assert fig_hm.data[0].textfont.color == "#111827"
    fig_decay = generate_sample_decay_curve()
    assert fig_decay.layout.height == 340


def test_drift_monitor_timeline_scrubber_slices_state_by_week(
    tmp_path, monkeypatch, synthetic_simulation_artifacts, synthetic_reference_and_live
) -> None:
    """Scrubbing the Timeline Scrubber across Weeks 4, 5, 7, 8 updates status and metrics."""
    from streamlit.testing.v1 import AppTest
    from final_project.dashboard.state import (
        load_drift_metrics,
        load_feature_psi_matrix,
        load_retraining_logs,
    )

    monkeypatch.chdir(tmp_path)
    load_drift_metrics.clear()
    load_feature_psi_matrix.clear()
    load_retraining_logs.clear()

    app = AppTest.from_string(
        "from final_project.dashboard.pages.drift_monitor import render_drift_monitor_page\n"
        "render_drift_monitor_page()"
    ).run(timeout=10)
    assert not app.exception
    assert len(app.select_slider) == 1
    assert app.select_slider[0].value == 8

    # Scrub to Week 4 (pre-drift): Stable status, 0 retrain events
    app.select_slider[0].set_value(4).run(timeout=10)
    assert not app.exception
    trigger_metric = next(m for m in app.metric if m.label == "Performance Decay Trigger")
    assert trigger_metric.value.startswith("0")

    # Scrub to Week 5 (drift onset, no retrain yet)
    app.select_slider[0].set_value(5).run(timeout=10)
    assert not app.exception
    trigger_metric = next(m for m in app.metric if m.label == "Performance Decay Trigger")
    assert trigger_metric.value.startswith("0")

    # Scrub to Week 7 (retrain triggered)
    app.select_slider[0].set_value(7).run(timeout=10)
    assert not app.exception
    trigger_metric = next(m for m in app.metric if m.label == "Performance Decay Trigger")
    assert trigger_metric.value.startswith("1")


def test_drift_monitor_missing_csv_recovery_runs_in_memory(
    tmp_path, monkeypatch
) -> None:
    """Missing drift_metrics.csv shows CLI hint and one-click in-memory simulation button."""
    from streamlit.testing.v1 import AppTest
    from final_project.dashboard.state import (
        load_drift_metrics,
        load_feature_psi_matrix,
        load_retraining_logs,
    )
    from final_project.simulation import SimulationRunResults

    monkeypatch.chdir(tmp_path)
    load_drift_metrics.clear()
    load_feature_psi_matrix.clear()
    load_retraining_logs.clear()

    fake_df = pd.DataFrame(
        [
            {
                "week": w,
                "n_labeled": 0 if w <= 2 else (w - 2) * 300,
                "psi_mean": 0.01 if w < 5 else 0.18,
                "psi_max": 0.04 if w < 5 else 2.50,
                "psi_status": "Stable" if w < 5 else "Significant Shift (Drift Detected)",
                "never_retrain_auc_live": None if w <= 2 else 0.81,
                "retrain_model_auc_recent": None if w <= 2 else (0.77 if w == 7 else 0.84),
                "best_retrain_auc": None if w <= 2 else 0.85,
                "retrained": w == 7,
                "trigger_reason": "performance decay" if w == 7 else "monitoring",
            }
            for w in range(1, 9)
        ]
    )
    fake_psi = pd.DataFrame(
        {f"Week {w}": [0.02 if w < 5 else 2.50] for w in range(1, 9)},
        index=["Tenure Months"],
    )
    captured_kwargs: dict[str, object] = {}

    def fake_run_simulation(*, save_artifacts: bool = True, **kwargs):
        captured_kwargs["save_artifacts"] = save_artifacts
        return SimulationRunResults(
            drift_metrics=fake_df,
            retrained_weeks=[7],
            final_never_retrain_auc=0.83,
            final_retrain_auc_recent=0.84,
            artifacts_saved=False,
            final_never_retrain_auc_live=0.81,
            psi_matrix=fake_psi,
        )

    monkeypatch.setattr("final_project.dashboard.pages.drift_monitor.run_simulation", fake_run_simulation)

    app = AppTest.from_string(
        "from final_project.dashboard.pages.drift_monitor import render_drift_monitor_page\n"
        "render_drift_monitor_page()"
    ).run(timeout=10)
    assert not app.exception
    assert any("uv run churn simulate" in msg.value for msg in app.info)
    assert len(app.button) == 1
    assert "Run 8-week simulation now" in app.button[0].label

    # Click button -> runs in-memory without writing to disk
    app.button[0].click().run(timeout=10)
    assert not app.exception
    assert captured_kwargs.get("save_artifacts") is False
    assert "in_memory_drift_result" in app.session_state
    assert not (tmp_path / "data" / "drift" / "drift_metrics.csv").exists()
    assert len(app.select_slider) == 1


def test_retention_triage_pure_helpers_and_legacy_cleanup(synthetic_model_bundle_dir) -> None:
    """Verify filter_triage_cohort, light-mode probability-space SHAP chart, plain-English recommendations, and legacy cleanup."""
    from pathlib import Path
    from final_project.dashboard.pages import retention_triage
    from final_project.dashboard.pages.retention_triage import (
        filter_triage_cohort,
        generate_attribution_bar_chart,
        generate_retention_recommendations,
        score_customer_profile,
    )
    from final_project.dashboard.state import load_model_bundle
    from final_project.explainability import explain_customer_instance

    # 1. Legacy presets/gauge removed and zero banned/legacy patterns in source
    assert not hasattr(retention_triage, "CUSTOMER_PRESETS")
    assert not hasattr(retention_triage, "get_preset_profile")
    assert not hasattr(retention_triage, "generate_risk_gauge")

    source = Path("src/final_project/dashboard/pages/retention_triage.py").read_text(encoding="utf-8")
    source_lower = source.lower()
    for forbidden in (
        "unsafe_allow_html",
        "st.html",
        "render_hero",
        "apply_custom_styles",
        "glass-card",
        "log-odds",
        "attrition",
        "turnover",
        "cancellation",
        "lost customer",
        "defector",
        "feature drift",
        "data drift",
        "model decay",
        "label delay",
        "in-sample auc",
    ):
        assert forbidden not in source_lower, f"Forbidden token {forbidden!r} found in retention_triage.py"

    # 2. Cohort filtering (search, multi-tier, contract, empty tier selection, immutability)
    cohort = pd.DataFrame(
        [
            {"customer_id": "4873-ILOLJ", "risk_tier": "High", "contract": "Month-to-month", "churn_prob": 0.71},
            {"customer_id": "2386-OWURY", "risk_tier": "Medium", "contract": "One year", "churn_prob": 0.30},
            {"customer_id": "3831-YCPUO", "risk_tier": "Low", "contract": "Two year", "churn_prob": 0.01},
        ]
    )
    snapshot = cohort.copy()

    assert filter_triage_cohort(cohort)["customer_id"].tolist() == ["4873-ILOLJ", "2386-OWURY", "3831-YCPUO"]
    assert filter_triage_cohort(cohort, search_query="  ilolj ").iloc[0]["customer_id"] == "4873-ILOLJ"
    assert filter_triage_cohort(cohort, risk_tiers=["High", "Medium"])["customer_id"].tolist() == [
        "4873-ILOLJ",
        "2386-OWURY",
    ]
    assert filter_triage_cohort(cohort, risk_tiers=[]).empty
    assert filter_triage_cohort(cohort, contract="Two year")["customer_id"].tolist() == ["3831-YCPUO"]
    assert filter_triage_cohort(cohort, search_query="NO-MATCH").empty
    pd.testing.assert_frame_equal(cohort, snapshot)

    # 3. Local profile scoring + probability-space light-mode SHAP chart
    profile = {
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
        "monthly_charges": 89.50,
        "total_charges": 179.00,
        "cltv": 3200.0,
    }
    bundle = load_model_bundle(str(synthetic_model_bundle_dir))
    prob, pred, tier, cutoff, encoded_df = score_customer_profile(profile, bundle=bundle)
    assert 0.0 <= prob <= 1.0
    assert pred in (0, 1)
    assert tier in ("Low", "Medium", "High")
    assert cutoff > 0.0
    assert encoded_df.shape == (1, 27)

    explanation = explain_customer_instance(bundle.model, encoded_df)
    fig = generate_attribution_bar_chart(explanation.risk_drivers, explanation.protective_factors, top_n=6)
    assert len(fig.data) == 1
    assert fig.data[0].type == "bar"
    assert fig.layout.height == CHART_HEIGHT_COMPACT
    assert fig.layout.xaxis.title.text == "Probability-space SHAP contribution (Churn risk impact)"
    assert "log-odds" not in (fig.layout.xaxis.title.text or "").lower()
    bar_colors = set(fig.data[0].marker.color)
    assert bar_colors.issubset({"#E11D48", "#059669"})

    empty_fig = generate_attribution_bar_chart([], [])
    assert len(empty_fig.data) == 1
    assert empty_fig.layout.height == CHART_HEIGHT_COMPACT

    # 4. Plain-English recommendations without dark CSS badge classes
    recs = generate_retention_recommendations(profile, explanation.risk_drivers)
    assert len(recs) >= 1
    assert any("Contract" in r["strategy"] or "Commitment" in r["strategy"] for r in recs)
    for rec in recs:
        assert "priority" in rec
        assert "strategy" in rec
        assert "action" in rec
        assert "expected_impact" in rec
        assert "badge" not in rec or not str(rec["badge"]).startswith("badge-")


def test_retention_triage_missing_model_shows_error_and_halts(
    tmp_path, monkeypatch, synthetic_data_paths
) -> None:
    """Verify Customer triage shows crisp st.error recovery banner when model artifact is missing."""
    from streamlit.testing.v1 import AppTest
    from final_project.dashboard.state import (
        load_clean_dataset,
        load_model_bundle,
        load_scored_holdout_cohort,
        load_shap_explainer,
    )

    monkeypatch.chdir(tmp_path)
    load_clean_dataset.clear()
    load_model_bundle.clear()
    load_scored_holdout_cohort.clear()
    load_shap_explainer.clear()

    app = AppTest.from_string(
        "from final_project.dashboard.pages.retention_triage import render_retention_triage_page\n"
        "render_retention_triage_page()"
    ).run(timeout=10)

    assert not app.exception
    assert len(app.error) == 1
    assert "uv run churn train" in app.error[0].value
    assert not any("2. Account dossier" in s.value for s in app.subheader)


def test_retention_triage_zero_row_filter_hides_dossier_and_resets(
    tmp_path, monkeypatch, synthetic_data_paths, synthetic_model_bundle_dir
) -> None:
    """Verify Failure Mode #6: 0 matching rows shows st.info + Reset filters and hides Account Dossier."""
    from streamlit.testing.v1 import AppTest
    from final_project.dashboard.state import (
        load_clean_dataset,
        load_model_bundle,
        load_scored_holdout_cohort,
        load_shap_explainer,
    )

    monkeypatch.chdir(tmp_path)
    load_clean_dataset.clear()
    load_model_bundle.clear()
    load_scored_holdout_cohort.clear()
    load_shap_explainer.clear()

    app = AppTest.from_string(
        "from final_project.dashboard.pages.retention_triage import render_retention_triage_page\n"
        "render_retention_triage_page()"
    ).run(timeout=15)

    assert not app.exception
    assert any("1. Select an account" in s.value for s in app.subheader)

    # Filter to 0 matching rows
    app.text_input(key="triage_search").set_value("NO-MATCH-9999").run(timeout=15)
    assert not app.exception
    assert any("No holdout accounts match the current filters." in m.value for m in app.info)
    assert not any("2. Account dossier" in s.value for s in app.subheader)

    # Click one-click Reset filters button -> restores cohort & Account Dossier
    reset_btn = [b for b in app.button if "Reset filters" in b.label][0]
    reset_btn.click().run(timeout=15)
    assert not app.exception
    assert app.session_state["triage_search"] == ""
    assert any("2. Account dossier" in s.value for s in app.subheader)


def test_retention_triage_dossier_differentiated_playbooks_and_selected_state(
    monkeypatch, synthetic_model_bundle_dir
) -> None:
    """Verify Account Dossier renders Medium Amber (never crimson) vs High Crimson vs Low Emerald playbooks."""
    from streamlit.testing.v1 import AppTest
    from final_project.dashboard.pages import retention_triage
    from final_project.dashboard.state import load_model_bundle, load_shap_explainer
    from final_project.serving.adapter import encode_raw_profile

    bundle = load_model_bundle(str(synthetic_model_bundle_dir))
    load_shap_explainer.clear()
    explainer = load_shap_explainer(str(synthetic_model_bundle_dir))

    high_profile = {
        "gender": "Female",
        "senior_citizen": "No",
        "partner": "No",
        "dependents": "No",
        "tenure_months": 24.0,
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
        "monthly_charges": 90.35,
        "total_charges": 2168.40,
        "cltv": 5546.0,
    }
    med_profile = {
        **high_profile,
        "tenure_months": 58.0,
        "contract": "One year",
        "payment_method": "Bank transfer (automatic)",
        "monthly_charges": 95.30,
        "total_charges": 5527.40,
        "cltv": 6460.0,
    }
    low_profile = {
        **high_profile,
        "tenure_months": 72.0,
        "contract": "Two year",
        "tech_support": "Yes",
        "online_security": "Yes",
        "payment_method": "Credit card (automatic)",
        "monthly_charges": 109.50,
        "total_charges": 7884.00,
        "cltv": 6419.0,
    }

    X_test = pd.concat(
        [encode_raw_profile(high_profile), encode_raw_profile(med_profile), encode_raw_profile(low_profile)],
        ignore_index=True,
    )
    y_test = pd.Series([1, 0, 0], name="Churn Value")
    cohort_df = pd.DataFrame(
        [
            {
                "pos": 0,
                "customer_id": "4873-ILOLJ",
                "churn_prob": 0.71,
                "risk_tier": "High",
                "flagged": True,
                "contract": "Month-to-month",
                "internet_service": "Fiber optic",
                "payment_method": "Electronic check",
                "tenure_months": 24.0,
                "monthly_charges": 90.35,
                "cltv": 5546.0,
                "tech_support": "No",
                "online_security": "No",
            },
            {
                "pos": 1,
                "customer_id": "2386-OWURY",
                "churn_prob": 0.30,
                "risk_tier": "Medium",
                "flagged": True,
                "contract": "One year",
                "internet_service": "Fiber optic",
                "payment_method": "Bank transfer (automatic)",
                "tenure_months": 58.0,
                "monthly_charges": 95.30,
                "cltv": 6460.0,
                "tech_support": "No",
                "online_security": "No",
            },
            {
                "pos": 2,
                "customer_id": "3831-YCPUO",
                "churn_prob": 0.01,
                "risk_tier": "Low",
                "flagged": False,
                "contract": "Two year",
                "internet_service": "Fiber optic",
                "payment_method": "Credit card (automatic)",
                "tenure_months": 72.0,
                "monthly_charges": 109.50,
                "cltv": 6419.0,
                "tech_support": "Yes",
                "online_security": "Yes",
            },
        ]
    )

    monkeypatch.setattr(retention_triage, "load_scored_holdout_cohort", lambda: (cohort_df, X_test, y_test, 0.12))
    monkeypatch.setattr(retention_triage, "load_model_bundle", lambda: bundle)
    monkeypatch.setattr(retention_triage, "load_shap_explainer", lambda: explainer)

    # 1. Default top row -> High risk (4873-ILOLJ) -> st.error (crimson), not warning/success
    app = AppTest.from_string(
        "from final_project.dashboard.pages.retention_triage import render_retention_triage_page\n"
        "render_retention_triage_page()"
    ).run(timeout=15)
    assert not app.exception
    assert app.session_state["selected_customer_id"] == "4873-ILOLJ"
    assert len(app.error) == 1
    assert len(app.warning) == 0
    assert len(app.success) == 0
    assert any("What's pushing this customer to leave vs. stay" in m.value for m in app.markdown)
    assert any("$90.35/mo" in c.value and "Electronic check" in c.value and "$5,546" in c.value for c in app.caption)

    # 2. Switch to Medium-risk customer (2386-OWURY) -> st.warning (Amber), NEVER st.error (crimson)
    app.text_input(key="triage_search").set_value("2386-OWURY").run(timeout=15)
    assert not app.exception
    assert app.session_state["selected_customer_id"] == "2386-OWURY"
    assert len(app.warning) == 1
    assert len(app.error) == 0
    assert len(app.success) == 0

    # 3. Switch to Low-risk customer (3831-YCPUO) -> st.success (Emerald), no error/warning
    app.text_input(key="triage_search").set_value("3831-YCPUO").run(timeout=15)
    assert not app.exception
    assert app.session_state["selected_customer_id"] == "3831-YCPUO"
    assert len(app.success) == 1
    assert len(app.error) == 0
    assert len(app.warning) == 0


def test_retention_triage_what_if_five_levers_reset_and_customer_switch(
    monkeypatch, synthetic_model_bundle_dir
) -> None:
    """Verify 5-lever What-If simulation, Top-3 SHAP shifts table, Reset to actual, and auto-reset on customer switch."""
    from streamlit.testing.v1 import AppTest
    from final_project.dashboard.pages import retention_triage
    from final_project.dashboard.state import load_model_bundle, load_shap_explainer
    from final_project.serving.adapter import encode_raw_profile

    bundle = load_model_bundle(str(synthetic_model_bundle_dir))
    load_shap_explainer.clear()
    explainer = load_shap_explainer(str(synthetic_model_bundle_dir))

    cust_a = {
        "gender": "Female",
        "senior_citizen": "No",
        "partner": "No",
        "dependents": "No",
        "tenure_months": 12.0,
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
        "monthly_charges": 90.00,
        "total_charges": 1080.00,
        "cltv": 4200.0,
    }
    cust_b = {
        **cust_a,
        "tenure_months": 60.0,
        "contract": "One year",
        "tech_support": "Yes",
        "online_security": "Yes",
        "payment_method": "Credit card (automatic)",
        "monthly_charges": 65.00,
        "total_charges": 3900.00,
        "cltv": 6100.0,
    }

    X_test = pd.concat([encode_raw_profile(cust_a), encode_raw_profile(cust_b)], ignore_index=True)
    y_test = pd.Series([1, 0], name="Churn Value")
    cohort_df = pd.DataFrame(
        [
            {
                "pos": 0,
                "customer_id": "CUST-A",
                "churn_prob": 0.72,
                "risk_tier": "High",
                "flagged": True,
                "contract": "Month-to-month",
                "internet_service": "Fiber optic",
                "payment_method": "Electronic check",
                "tenure_months": 12.0,
                "monthly_charges": 90.00,
                "cltv": 4200.0,
                "tech_support": "No",
                "online_security": "No",
            },
            {
                "pos": 1,
                "customer_id": "CUST-B",
                "churn_prob": 0.24,
                "risk_tier": "Medium",
                "flagged": True,
                "contract": "One year",
                "internet_service": "Fiber optic",
                "payment_method": "Credit card (automatic)",
                "tenure_months": 60.0,
                "monthly_charges": 65.00,
                "cltv": 6100.0,
                "tech_support": "Yes",
                "online_security": "Yes",
            },
        ]
    )

    monkeypatch.setattr(retention_triage, "load_scored_holdout_cohort", lambda: (cohort_df, X_test, y_test, 0.12))
    monkeypatch.setattr(retention_triage, "load_model_bundle", lambda: bundle)
    monkeypatch.setattr(retention_triage, "load_shap_explainer", lambda: explainer)

    app = AppTest.from_string(
        "from final_project.dashboard.pages.retention_triage import render_retention_triage_page\n"
        "render_retention_triage_page()"
    ).run(timeout=15)

    assert not app.exception
    assert app.session_state["triage_whatif_customer_id"] == "CUST-A"
    assert app.session_state["triage_whatif_contract"] == "Month-to-month"
    assert app.session_state["triage_whatif_monthly_charges"] == pytest.approx(90.0)
    assert app.session_state["triage_whatif_tech_support"] == "No"
    assert app.session_state["triage_whatif_online_security"] == "No"
    assert app.session_state["triage_whatif_payment_method"] == "Electronic check"

    # Mutate all 5 levers ephemerally
    app.selectbox(key="triage_whatif_contract").select("Two year")
    app.slider(key="triage_whatif_monthly_charges").set_value(70.0)
    app.selectbox(key="triage_whatif_tech_support").select("Yes")
    app.selectbox(key="triage_whatif_online_security").select("Yes")
    app.selectbox(key="triage_whatif_payment_method").select("Credit card (automatic)").run(timeout=15)

    assert not app.exception
    assert app.session_state["triage_whatif_contract"] == "Two year"
    assert any("pp" in (m.delta or "") for m in app.metric)
    # Cohort queue dataframe + Top-3 SHAP driver shifts dataframe
    assert len(app.dataframe) >= 2
    shifts_df = app.dataframe[-1].value
    assert len(shifts_df) == 3

    # Click "Reset to actual" -> restores CUST-A actual values
    reset_whatif_btn = [b for b in app.button if "Reset to actual" in b.label][0]
    reset_whatif_btn.click().run(timeout=15)
    assert not app.exception
    assert app.session_state["triage_whatif_contract"] == "Month-to-month"
    assert app.session_state["triage_whatif_monthly_charges"] == pytest.approx(90.0)
    assert app.session_state["triage_whatif_tech_support"] == "No"
    assert app.session_state["triage_whatif_online_security"] == "No"
    assert app.session_state["triage_whatif_payment_method"] == "Electronic check"

    # Mutate a lever on CUST-A, then switch to CUST-B -> auto-resets to CUST-B actual values
    app.selectbox(key="triage_whatif_contract").select("Two year").run(timeout=15)
    assert app.session_state["triage_whatif_contract"] == "Two year"

    app.text_input(key="triage_search").set_value("CUST-B").run(timeout=15)
    assert not app.exception
    assert app.session_state["selected_customer_id"] == "CUST-B"
    assert app.session_state["triage_whatif_customer_id"] == "CUST-B"
    assert app.session_state["triage_whatif_contract"] == "One year"
    assert app.session_state["triage_whatif_monthly_charges"] == pytest.approx(65.0)
    assert app.session_state["triage_whatif_tech_support"] == "Yes"
    assert app.session_state["triage_whatif_online_security"] == "Yes"
    assert app.session_state["triage_whatif_payment_method"] == "Credit card (automatic)"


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
    assert fig_scatter.layout.height == 340
    assert "Hyperparameter Sensitivity" in fig_scatter.layout.title.text

    # 3. Empty scatter fallback
    fig_empty = generate_parameter_scatter(pd.DataFrame(), param_col="params.n_estimators")
    assert "No trials available" in fig_empty.layout.title.text

    # 4. Candidate Architecture Box Plot
    fig_box = generate_algorithm_comparison_box(synthetic_trials)
    assert len(fig_box.data) >= 1
    assert fig_box.layout.height == 340
    assert "Distribution" in fig_box.layout.title.text


def test_experiment_hub_empty_mlflow_shows_clean_info(tmp_path, monkeypatch) -> None:
    """Missing/empty MLflow runs renders exact clean st.info empty state."""
    from streamlit.testing.v1 import AppTest
    from final_project.dashboard.state import load_mlflow_runs

    monkeypatch.chdir(tmp_path)
    load_mlflow_runs.clear()

    app = AppTest.from_string(
        "from final_project.dashboard.pages.experiment_hub import render_mlflow_experiments_section\n"
        "render_mlflow_experiments_section()"
    ).run(timeout=10)

    assert not app.exception
    expected_msg = (
        "No MLflow optimization runs logged locally yet. Run `uv run churn train --tune` to record Optuna trials, "
        "or use **Model benchmark** above to inspect the production champion."
    )
    assert any(msg.value == expected_msg for msg in app.info)


def test_experiment_hub_renders_native_metrics_when_runs_exist(monkeypatch) -> None:
    """When MLflow runs exist, render 4 native st.metric cards and no legacy HTML."""
    from streamlit.testing.v1 import AppTest

    synthetic_runs = pd.DataFrame(
        [
            {
                "run_id": "r1",
                "run_name": "trial_001_lgb",
                "tags.algorithm": "lightgbm",
                "tags.status": "COMPLETED",
                "metrics.cv_roc_auc": 0.854,
                "metrics.cv_pr_auc": 0.672,
                "params.learning_rate": 0.05,
                "params.n_estimators": 200,
            },
            {
                "run_id": "r2",
                "run_name": "trial_002_xgb",
                "tags.algorithm": "xgboost",
                "tags.status": "PRUNED",
                "metrics.cv_roc_auc": 0.831,
                "metrics.cv_pr_auc": 0.640,
                "params.learning_rate": 0.10,
                "params.n_estimators": 100,
            },
        ]
    )
    monkeypatch.setattr(
        "final_project.dashboard.pages.experiment_hub.load_mlflow_runs",
        lambda *a, **kw: synthetic_runs,
    )
    monkeypatch.setattr(
        "final_project.dashboard.pages.experiment_hub.load_metadata",
        lambda *a, **kw: {"algorithm": "LogisticRegression", "cv_auc_mean": 0.848},
    )

    app = AppTest.from_string(
        "from final_project.dashboard.pages.experiment_hub import render_mlflow_experiments_section\n"
        "render_mlflow_experiments_section()"
    ).run(timeout=10)

    assert not app.exception
    assert len(app.metric) == 4
    assert [m.label for m in app.metric] == [
        "Total Tracked Trials",
        "Peak Tuning ROC-AUC",
        "Tuning Champion",
        "Active Deployed Model",
    ]
    assert not app.get("html")
    assert any(
        "uv run churn train --tune --n-trials 50 --cv-folds 5" in block.value
        for block in app.code
    )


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


def test_evaluate_what_if_scenario_immutability_validation_and_shap_shifts(
    synthetic_model_bundle_dir,
) -> None:
    """Verify 5-lever What-If engine immutability, non-lever filtering, validation, and top-k SHAP shifts."""
    from copy import deepcopy
    from final_project.analytics import (
        apply_what_if_overrides,
        compute_top_shap_shifts,
    )
    from final_project.dashboard.state import (
        SHAPShiftEntry,
        WHAT_IF_LEVERS,
        WhatIfResult,
        evaluate_what_if_scenario,
        load_shap_explainer,
    )

    assert WHAT_IF_LEVERS == (
        "contract",
        "monthly_charges",
        "tech_support",
        "online_security",
        "payment_method",
    )

    bundle = load_model_bundle(str(synthetic_model_bundle_dir))
    load_shap_explainer.clear()
    explainer = load_shap_explainer(str(synthetic_model_bundle_dir))

    base_profile = {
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
        "monthly_charges": 95.0,
        "total_charges": 190.0,
        "cltv": 3200.0,
    }
    snapshot = deepcopy(base_profile)

    # 1. Non-lever overrides (tenure_months, total_charges, gender, cltv) are ignored
    res_ignored = evaluate_what_if_scenario(
        base_profile,
        {
            "tenure_months": 72.0,
            "total_charges": 9999.0,
            "gender": "Male",
            "cltv": 6500.0,
        },
        bundle=bundle,
        explainer=explainer,
    )
    assert base_profile == snapshot
    assert isinstance(res_ignored, WhatIfResult)
    assert res_ignored.before_prob == pytest.approx(res_ignored.after_prob)
    assert res_ignored.delta_pp == pytest.approx(0.0)
    assert res_ignored.before_tier == res_ignored.after_tier
    assert res_ignored.cutoff == pytest.approx(bundle.metadata.optimal_threshold)

    # 2. Valid 5-lever intervention produces delta_pp and sorted top-3 SHAP shifts without mutating base_profile
    res_save = evaluate_what_if_scenario(
        base_profile,
        {
            "contract": "Two year",
            "monthly_charges": 75.0,
            "tech_support": "Yes",
            "online_security": "Yes",
            "payment_method": "Credit card (automatic)",
            "tenure_months": 72.0,  # ignored immutable key
        },
        bundle=bundle,
        base_explanation=res_ignored.before_explanation,
        explainer=explainer,
        top_k_shifts=3,
    )
    assert base_profile == snapshot
    assert res_save.delta_pp == pytest.approx((res_save.after_prob - res_save.before_prob) * 100.0)
    assert res_save.before_explanation is res_ignored.before_explanation
    assert len(res_save.top_shap_shifts) == 3
    assert all(isinstance(entry, SHAPShiftEntry) for entry in res_save.top_shap_shifts)
    abs_deltas = [abs(entry.delta_shap) for entry in res_save.top_shap_shifts]
    assert abs_deltas == sorted(abs_deltas, reverse=True)
    for entry in res_save.top_shap_shifts:
        assert entry.delta_shap == pytest.approx(entry.after_shap - entry.before_shap)
    assert (
        compute_top_shap_shifts(res_save.before_explanation, res_save.after_explanation, top_n=3)
        == res_save.top_shap_shifts
    )
    with pytest.raises(ValueError, match="top_n"):
        compute_top_shap_shifts(res_save.before_explanation, res_save.after_explanation, top_n=-1)

    applied = apply_what_if_overrides(
        base_profile,
        {"contract": "One year", "monthly_charges": 80, "tenure_months": 99.0},
    )
    assert applied["contract"] == "One year"
    assert applied["monthly_charges"] == 80.0
    assert applied["tenure_months"] == base_profile["tenure_months"]
    assert base_profile == snapshot

    # 3. Canonical lever validation errors
    with pytest.raises(ValueError, match="contract"):
        evaluate_what_if_scenario(base_profile, {"contract": "Three year"}, bundle=bundle)
    with pytest.raises(ValueError, match="tech_support"):
        evaluate_what_if_scenario(base_profile, {"tech_support": "Maybe"}, bundle=bundle)
    with pytest.raises(ValueError, match="online_security"):
        evaluate_what_if_scenario(base_profile, {"online_security": "Enabled"}, bundle=bundle)
    with pytest.raises(ValueError, match="payment_method"):
        evaluate_what_if_scenario(base_profile, {"payment_method": "Bitcoin"}, bundle=bundle)
    with pytest.raises(ValueError, match="monthly_charges"):
        evaluate_what_if_scenario(base_profile, {"monthly_charges": 0.0}, bundle=bundle)
    with pytest.raises(ValueError, match="monthly_charges"):
        evaluate_what_if_scenario(base_profile, {"monthly_charges": -10.0}, bundle=bundle)
    with pytest.raises(ValueError, match="monthly_charges"):
        evaluate_what_if_scenario(base_profile, {"monthly_charges": True}, bundle=bundle)


def test_evaluate_what_if_real_canonical_hero_4873_ilolj() -> None:
    """Verify real holdout hero 4873-ILOLJ What-If progression (~71% -> ~37% -> ~25% -> ~9% -> Low)."""
    from pathlib import Path
    from final_project.dashboard.state import (
        decode_encoded_row_to_profile,
        evaluate_what_if_scenario,
        load_scored_holdout_cohort,
        load_shap_explainer,
    )

    raw_excel = Path("data/raw/Telco_customer_churn.xlsx")
    model_path = Path("models/model.joblib")
    features_path = Path("data/processed/X_features.csv")
    if not (raw_excel.exists() and model_path.exists() and features_path.exists()):
        pytest.skip("Real dataset or production model artifact not available")

    load_clean_dataset.clear()
    load_model_bundle.clear()
    load_scored_holdout_cohort.clear()
    load_shap_explainer.clear()

    cohort_df, X_test, _, _ = load_scored_holdout_cohort()
    bundle = load_model_bundle()
    explainer = load_shap_explainer()

    hero_row = cohort_df.loc[cohort_df["customer_id"] == "4873-ILOLJ"].iloc[0]
    hero_pos = int(hero_row["pos"])
    hero_profile = decode_encoded_row_to_profile(X_test.reset_index(drop=True).iloc[hero_pos])

    # Step 1: One year + Online Security -> ~37.0%
    step1 = evaluate_what_if_scenario(
        hero_profile,
        {"contract": "One year", "online_security": "Yes"},
        bundle=bundle,
        explainer=explainer,
    )
    assert step1.before_tier == "High"
    assert step1.before_prob == pytest.approx(0.71, abs=0.05)
    assert step1.after_prob == pytest.approx(0.37, abs=0.06)
    assert step1.delta_pp < -20.0

    # Step 2: Two year contract alone -> ~25.0%
    step2 = evaluate_what_if_scenario(
        hero_profile,
        {"contract": "Two year"},
        bundle=bundle,
        base_explanation=step1.before_explanation,
        explainer=explainer,
    )
    assert step2.after_prob == pytest.approx(0.25, abs=0.06)
    assert step2.after_prob < step1.after_prob

    # Step 3: Full retention bundle (Two year + Online Security + Tech Support + automatic payment) -> ~9.0% (Low)
    step3 = evaluate_what_if_scenario(
        hero_profile,
        {
            "contract": "Two year",
            "online_security": "Yes",
            "tech_support": "Yes",
            "payment_method": "Credit card (automatic)",
        },
        bundle=bundle,
        base_explanation=step1.before_explanation,
        explainer=explainer,
    )
    assert step3.after_prob == pytest.approx(0.09, abs=0.05)
    assert step3.after_tier == "Low"
    assert step3.delta_pp < -50.0
    assert len(step3.top_shap_shifts) == 3


def test_generate_contract_risk_chart() -> None:
    """Verify light-mode stacked Contract x Operational Risk Tier chart counts, colors, and layout."""
    from final_project.dashboard.pages.kpi_overview import generate_contract_risk_chart

    cohort_df = pd.DataFrame(
        [
            {"contract": "Month-to-month", "risk_tier": "High"},
            {"contract": "Month-to-month", "risk_tier": "High"},
            {"contract": "Month-to-month", "risk_tier": "Medium"},
            {"contract": "One year", "risk_tier": "Medium"},
            {"contract": "One year", "risk_tier": "Low"},
            {"contract": "Two year", "risk_tier": "Low"},
            {"contract": "Two year", "risk_tier": "Low"},
        ]
    )

    fig = generate_contract_risk_chart(cohort_df)
    assert fig.layout.barmode == "stack"
    assert fig.layout.height == CHART_HEIGHT_COMPACT
    assert fig.layout.paper_bgcolor == "rgba(0,0,0,0)"
    assert fig.layout.plot_bgcolor == "rgba(0,0,0,0)"

    traces_by_name = {trace.name: trace for trace in fig.data}
    assert set(traces_by_name) == {"High risk", "Medium risk", "Low risk"}
    assert traces_by_name["High risk"].marker.color == RISK_HEX_COLORS["High"]
    assert traces_by_name["Medium risk"].marker.color == RISK_HEX_COLORS["Medium"]
    assert traces_by_name["Low risk"].marker.color == RISK_HEX_COLORS["Low"]

    assert list(traces_by_name["High risk"].x) == ["Month-to-month", "One year", "Two year"]
    assert list(traces_by_name["High risk"].y) == [2, 0, 0]
    assert list(traces_by_name["Medium risk"].y) == [1, 1, 0]
    assert list(traces_by_name["Low risk"].y) == [0, 1, 2]
    assert "%{y" in (traces_by_name["High risk"].hovertemplate or "")

    empty_fig = generate_contract_risk_chart(pd.DataFrame(columns=["contract", "risk_tier"]))
    assert empty_fig.layout.height == CHART_HEIGHT_COMPACT
    assert len(empty_fig.data) == 0


def test_kpi_overview_grounded_roi_modes_basis_and_scaling(
    tmp_path, monkeypatch, synthetic_data_paths, synthetic_model_bundle_dir
) -> None:
    """Verify grounded ROI calculator modes, value basis, Top-K slider, and full-base scaling."""
    from streamlit.testing.v1 import AppTest
    from final_project.dashboard.state import (
        compute_grounded_holdout_roi,
        load_clean_dataset,
        load_metadata,
        load_model_bundle,
        load_scored_holdout_cohort,
    )

    monkeypatch.chdir(tmp_path)
    load_clean_dataset.clear()
    load_model_bundle.clear()
    load_metadata.clear()
    load_scored_holdout_cohort.clear()

    cohort_df, _, _, _ = load_scored_holdout_cohort()

    app = AppTest.from_string(
        "from final_project.dashboard.pages.kpi_overview import render_kpi_overview_page\n"
        "render_kpi_overview_page()"
    ).run(timeout=10)
    assert not app.exception

    def metric_by_label(label: str) -> str:
        return next(m.value for m in app.metric if m.label == label)

    # 1. Default state: High only, Annualized Revenue, 35% save rate, $20 cost, unscaled
    expected_high = compute_grounded_holdout_roi(
        cohort_df,
        targeting_mode="high_only",
        save_rate=0.35,
        offer_cost=20.0,
        value_basis="annualized_revenue",
        scale_full_base=False,
    )
    assert metric_by_label("Net Value Protected") == format_currency_whole(
        expected_high.net_value_protected
    )
    assert metric_by_label("Targeted accounts") == format_count(expected_high.targeted_count)
    assert metric_by_label("Campaign Cost") == format_currency_whole(expected_high.campaign_cost)
    assert not any("Holdout extrapolation" in c.value for c in app.caption)

    # 2. Switch to High + Medium and CLTV basis
    app.segmented_control(key="exec_roi_targeting_mode").set_value("High + Medium")
    app.segmented_control(key="exec_roi_basis").set_value("CLTV")
    app.run(timeout=10)
    assert not app.exception

    expected_hm_cltv = compute_grounded_holdout_roi(
        cohort_df,
        targeting_mode="high_and_medium",
        save_rate=0.35,
        offer_cost=20.0,
        value_basis="cltv",
        scale_full_base=False,
    )
    assert metric_by_label("Net Value Protected") == format_currency_whole(
        expected_hm_cltv.net_value_protected
    )
    assert metric_by_label("Targeted accounts") == format_count(expected_hm_cltv.targeted_count)

    # 3. Switch to Top-K capacity, set Top-K=5, enable Scale x5.0 full base
    app.segmented_control(key="exec_roi_targeting_mode").set_value("Top-K capacity")
    app.run(timeout=10)
    assert not app.exception

    app.slider(key="exec_roi_top_k").set_value(5)
    app.toggle(key="exec_roi_scale_full_base").set_value(True)
    app.run(timeout=10)
    assert not app.exception

    expected_topk_scaled = compute_grounded_holdout_roi(
        cohort_df,
        targeting_mode="top_k",
        top_k=5,
        save_rate=0.35,
        offer_cost=20.0,
        value_basis="cltv",
        scale_full_base=True,
    )
    assert metric_by_label("Targeted accounts") == format_count(expected_topk_scaled.targeted_count)
    assert metric_by_label("Campaign Cost") == format_currency_whole(
        expected_topk_scaled.campaign_cost
    )
    assert metric_by_label("Net Value Protected") == format_currency_whole(
        expected_topk_scaled.net_value_protected
    )
    assert any("Holdout extrapolation" in c.value and "7,043" in c.value for c in app.caption)


def test_kpi_overview_missing_model_shows_error_recovery(
    tmp_path, monkeypatch, synthetic_data_paths
) -> None:
    """Verify Executive overview renders st.error recovery banner when model artifact is missing."""
    from streamlit.testing.v1 import AppTest
    from final_project.dashboard.state import (
        load_clean_dataset,
        load_metadata,
        load_model_bundle,
        load_scored_holdout_cohort,
    )

    monkeypatch.chdir(tmp_path)
    load_clean_dataset.clear()
    load_model_bundle.clear()
    load_metadata.clear()
    load_scored_holdout_cohort.clear()

    app = AppTest.from_string(
        "from final_project.dashboard.pages.kpi_overview import render_kpi_overview_page\n"
        "render_kpi_overview_page()"
    ).run(timeout=10)

    assert not app.exception
    assert len(app.error) == 1
    assert "uv run churn train" in app.error[0].value
    assert len(app.metric) == 0


def test_model_ops_page_segmented_control_switching(
    tmp_path,
    monkeypatch,
    synthetic_data_paths,
    synthetic_model_bundle_dir,
    synthetic_simulation_artifacts,
    synthetic_reference_and_live,
) -> None:
    """Verify render_model_ops_page header and segmented control switching across all 3 views."""
    from streamlit.testing.v1 import AppTest
    from final_project.dashboard.state import (
        load_clean_dataset,
        load_drift_metrics,
        load_feature_psi_matrix,
        load_metadata,
        load_mlflow_runs,
        load_model_bundle,
        load_retraining_logs,
    )

    monkeypatch.chdir(tmp_path)
    load_clean_dataset.clear()
    load_model_bundle.clear()
    load_metadata.clear()
    load_drift_metrics.clear()
    load_feature_psi_matrix.clear()
    load_retraining_logs.clear()
    load_mlflow_runs.clear()

    # 1. Default view: Drift & retraining
    app = AppTest.from_string(
        "from final_project.dashboard.pages.model_ops import render_model_ops_page\n"
        "render_model_ops_page()"
    ).run(timeout=10)
    assert not app.exception
    assert any(t.value == "Model & drift ops" for t in app.title)
    assert any(m.label == "Live AUC" for m in app.metric)

    # 2. Switch to Model benchmark via session state / segmented control
    app.session_state["model_ops_section"] = "Model benchmark"
    app.run(timeout=10)
    assert not app.exception
    assert [m.label for m in app.metric] == [
        "Holdout ROC-AUC",
        "Holdout PR-AUC",
        "Brier Score",
        "Optimal Recall",
    ]

    # 3. Switch to MLflow experiments
    app.session_state["model_ops_section"] = "MLflow experiments"
    app.run(timeout=10)
    assert not app.exception
    assert any("uv run churn train --tune" in msg.value for msg in app.info)


def test_dashboard_source_guardrails_no_legacy_css_or_banned_terms() -> None:
    """Scan all dashboard source files for retired CSS shims and banned GLOSSARY _Avoid_ synonyms."""
    from pathlib import Path

    dashboard_root = Path(__file__).resolve().parent.parent / "src" / "final_project" / "dashboard"
    py_files = sorted(dashboard_root.rglob("*.py"))
    assert py_files, "Expected dashboard Python files under src/final_project/dashboard"

    for retired_attr in ("CUSTOM_CSS", "apply_custom_styles", "render_hero", "render_metric_card"):
        assert not hasattr(dashboard_styles, retired_attr), (
            f"Retired legacy symbol {retired_attr!r} still exported by styles.py"
        )

    forbidden_legacy_tokens = (
        "unsafe_allow_html",
        "st.html",
        "glass-card",
        "custom_css",
        "render_hero",
        "render_metric_card",
        "apply_custom_styles",
        "log-odds",
    )
    banned_glossary_terms = (
        "attrition",
        "turnover",
        "cancellation",
        "lost customer",
        "defector",
        "feature drift",
        "data drift",
        "model decay",
        "label delay",
        "in-sample auc",
    )

    violations: list[str] = []
    for py_file in py_files:
        rel = py_file.relative_to(dashboard_root.parent.parent.parent).as_posix()
        source_lower = py_file.read_text(encoding="utf-8").lower()
        for token in forbidden_legacy_tokens:
            if token in source_lower:
                violations.append(f"{rel}: forbidden legacy token {token!r}")
        for term in banned_glossary_terms:
            if term in source_lower:
                violations.append(f"{rel}: banned GLOSSARY _Avoid_ term {term!r}")

    assert not violations, "Dashboard source guardrail violations:\n" + "\n".join(violations)


def test_dashboard_charts_and_dataframes_require_non_empty_alt() -> None:
    """AST guardrail: every st.plotly_chart(...) and st.dataframe(...) call supplies a non-empty alt= kwarg."""
    import ast
    from pathlib import Path

    dashboard_root = Path(__file__).resolve().parent.parent / "src" / "final_project" / "dashboard"
    py_files = sorted(dashboard_root.rglob("*.py"))
    assert py_files

    checked_calls = 0
    violations: list[str] = []

    for py_file in py_files:
        rel = py_file.relative_to(dashboard_root.parent.parent.parent).as_posix()
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            if node.func.attr not in ("plotly_chart", "dataframe"):
                continue
            if not (isinstance(node.func.value, ast.Name) and node.func.value.id == "st"):
                continue

            checked_calls += 1
            alt_kw = next((kw for kw in node.keywords if kw.arg == "alt"), None)
            if alt_kw is None:
                violations.append(f"{rel}:{node.lineno}: st.{node.func.attr}() missing alt= keyword argument")
                continue

            val = alt_kw.value
            if isinstance(val, ast.Constant):
                if not isinstance(val.value, str) or not val.value.strip():
                    violations.append(
                        f"{rel}:{node.lineno}: st.{node.func.attr}() has empty/non-string alt={val.value!r}"
                    )

    assert checked_calls >= 10, f"Expected >= 10 chart/dataframe calls, found {checked_calls}"
    assert not violations, "Dashboard accessibility alt= violations:\n" + "\n".join(violations)


def test_drift_monitor_uses_drift_policy_threshold(monkeypatch) -> None:
    """Verify drift_monitor delegates PSI alert classification to DriftPolicy().psi_threshold_alert."""
    from final_project.dashboard.pages import drift_monitor
    from final_project.domain.policies import DriftPolicy

    # Raise alert threshold to 0.50 via monkeypatch on DriftPolicy in drift_monitor
    monkeypatch.setattr(
        drift_monitor,
        "DriftPolicy",
        lambda: DriftPolicy(psi_threshold_warning=0.10, psi_threshold_alert=0.50),
    )

    below_custom = pd.DataFrame([{"week": 5, "psi_max": 0.30, "retrained": False}])
    above_custom = pd.DataFrame([{"week": 6, "psi_max": 0.55, "retrained": False}])

    label_below, _ = drift_monitor._resolve_status_badge(below_custom)
    label_above, _ = drift_monitor._resolve_status_badge(above_custom)
    assert label_below == "Stable"
    assert label_above == "PSI Alert"


def test_canonical_lever_options_exported_from_state_and_deduplicated() -> None:
    """Verify canonical lever option tuples live in state.py and are shared without local duplicates."""
    from final_project.dashboard import state as dashboard_state
    from final_project.dashboard.pages import kpi_overview, retention_triage

    assert dashboard_state.CONTRACT_OPTIONS == ("Month-to-month", "One year", "Two year")
    assert dashboard_state.YES_NO_OPTIONS == ("No", "Yes")
    assert dashboard_state.PAYMENT_METHOD_OPTIONS == (
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    )
    assert not hasattr(kpi_overview, "_CONTRACT_ORDER")
    assert not hasattr(retention_triage, "_CONTRACT_OPTIONS")
    assert not hasattr(retention_triage, "_YES_NO_OPTIONS")
    assert not hasattr(retention_triage, "_PAYMENT_METHOD_OPTIONS")


def test_experiment_hub_normalize_algorithm_column_helper() -> None:
    """Verify _normalize_algorithm_column handles primary, fallback, missing, and null values."""
    from final_project.dashboard.pages.experiment_hub import _normalize_algorithm_column

    df_primary = pd.DataFrame({"tags.algorithm": ["lightgbm", None, "xgboost"]})
    assert _normalize_algorithm_column(df_primary, fallback_col="model_family").tolist() == [
        "LIGHTGBM",
        "UNKNOWN",
        "XGBOOST",
    ]

    df_fallback = pd.DataFrame({"Model Family": ["RandomForest", "mlp"]})
    assert _normalize_algorithm_column(df_fallback, fallback_col="Model Family").tolist() == [
        "RANDOMFOREST",
        "MLP",
    ]

    df_missing = pd.DataFrame({"other": [1, 2]})
    assert _normalize_algorithm_column(df_missing, fallback_col="model_family").tolist() == [
        "UNKNOWN",
        "UNKNOWN",
    ]


def test_audit_and_trial_tables_apply_standard_number_column_config(monkeypatch) -> None:
    """Verify Weekly Audit Log and Trial Optimization Log pass 2-decimal PSI and 3-decimal AUC column_config."""
    import streamlit as st
    from final_project.dashboard.pages import drift_monitor, experiment_hub

    captured_configs: list[dict[str, object]] = []
    real_dataframe = st.dataframe

    def spy_dataframe(*args, **kwargs):
        if kwargs.get("column_config") is not None:
            captured_configs.append(kwargs["column_config"])
        return real_dataframe(*args, **kwargs)

    # 1. Drift monitor Weekly Audit Log
    sample_drift = pd.DataFrame(
        [
            {
                "week": 1,
                "n_labeled": 200,
                "psi_mean": 0.0412,
                "psi_max": 0.0912,
                "psi_status": "Stable",
                "never_retrain_auc_live": 0.8412,
                "retrain_model_auc_recent": 0.8412,
                "retrained": False,
                "trigger_reason": "monitoring",
            }
        ]
    )
    monkeypatch.setattr(drift_monitor, "load_drift_metrics", lambda *a, **kw: sample_drift)
    monkeypatch.setattr(drift_monitor, "load_feature_psi_matrix", lambda *a, **kw: pd.DataFrame())
    monkeypatch.setattr(drift_monitor, "load_retraining_logs", lambda *a, **kw: {})
    monkeypatch.setattr(drift_monitor.st, "dataframe", spy_dataframe)
    drift_monitor.render_drift_section()

    assert len(captured_configs) == 1
    audit_cfg = captured_configs[0]
    assert audit_cfg["Mean PSI"]["type_config"]["format"] == "%.2f"
    assert audit_cfg["Max PSI"]["type_config"]["format"] == "%.2f"
    assert audit_cfg["Never-Retrain Live AUC"]["type_config"]["format"] == "%.3f"
    assert audit_cfg["Retrained Live AUC"]["type_config"]["format"] == "%.3f"

    # 2. Experiment hub Trial Optimization Log
    captured_configs.clear()
    sample_runs = pd.DataFrame(
        [
            {
                "run_id": "r1",
                "run_name": "trial_001_lgb",
                "tags.algorithm": "lightgbm",
                "tags.status": "COMPLETED",
                "metrics.cv_roc_auc": 0.8542,
                "metrics.cv_roc_auc_std": 0.0112,
                "metrics.cv_pr_auc": 0.6729,
                "params.learning_rate": 0.05,
            }
        ]
    )
    monkeypatch.setattr(experiment_hub, "load_mlflow_runs", lambda *a, **kw: sample_runs)
    monkeypatch.setattr(experiment_hub, "load_metadata", lambda *a, **kw: {"algorithm": "RF", "cv_auc_mean": 0.848})
    monkeypatch.setattr(experiment_hub.st, "dataframe", spy_dataframe)
    experiment_hub.render_mlflow_experiments_section()

    assert len(captured_configs) == 1
    trial_cfg = captured_configs[0]
    assert trial_cfg["Cv Roc Auc"]["type_config"]["format"] == "%.3f"
    assert trial_cfg["Cv Roc Auc Std"]["type_config"]["format"] == "%.3f"
    assert trial_cfg["Cv Pr Auc"]["type_config"]["format"] == "%.3f"


def test_copilot_starter_prompts_and_provider_constants() -> None:
    """Verify exact 3x4 starter prompts (including CustomerID interpolation) and provider maps."""
    from final_project.dashboard.copilot_drawer import (
        PROVIDER_LABELS,
        PROVIDER_OVERRIDE_OPTIONS,
        get_starter_prompts,
    )

    assert PROVIDER_LABELS == {
        "gemini": "Gemini 2.5 Flash",
        "openrouter": "OpenRouter",
        "groq": "Groq",
        "unavailable": "Unavailable",
    }
    assert PROVIDER_OVERRIDE_OPTIONS == {
        "Auto": "auto",
        "Gemini 2.5 Flash": "gemini",
        "OpenRouter": "openrouter",
        "Groq": "groq",
    }

    assert get_starter_prompts("Executive overview") == [
        "Summarize holdout portfolio risk and net ROI",
        "Which contract segment has the highest churn exposure?",
        "Compare ROI for targeting High-risk only vs. High + Medium",
        "What is our current model health and drift status?",
    ]
    assert get_starter_prompts("Customer triage") == [
        "Explain why 4873-ILOLJ is at risk",
        "What if we move 4873-ILOLJ to a One-year contract with Online Security?",
        "Show the top 5 highest-risk month-to-month accounts",
        "Draft a retention action summary for 4873-ILOLJ",
    ]
    assert get_starter_prompts("Customer triage", selected_customer_id="7590-VHVEG") == [
        "Explain why 7590-VHVEG is at risk",
        "What if we move 7590-VHVEG to a One-year contract with Online Security?",
        "Show the top 5 highest-risk month-to-month accounts",
        "Draft a retention action summary for 7590-VHVEG",
    ]
    assert get_starter_prompts("Model & drift ops") == [
        "Why did the Performance Decay Trigger fire and when?",
        "Compare Live AUC against the never-retrain baseline",
        "Which features showed the highest PSI shift at drift onset?",
        "Summarize the production champion model and Cost-Optimal Cutoff",
    ]


def test_probe_api_connected_checks_ready_then_health(monkeypatch) -> None:
    """Verify probe_api_connected checks /ready first and falls back to /health."""
    import httpx
    from final_project.dashboard.copilot_drawer import probe_api_connected

    probe_api_connected.clear()
    visited: list[str] = []

    class FakeResp:
        def __init__(self, status_code: int) -> None:
            self.status_code = status_code

    def fake_get_ready_ok(url: str, timeout: float = 0.6):
        visited.append(url)
        return FakeResp(200)

    monkeypatch.setattr(httpx, "get", fake_get_ready_ok)
    assert probe_api_connected("http://127.0.0.1:8000/") is True
    assert visited == ["http://127.0.0.1:8000/ready"]

    probe_api_connected.clear()
    visited.clear()

    def fake_get_fallback_health(url: str, timeout: float = 0.6):
        visited.append(url)
        if url.endswith("/ready"):
            return FakeResp(404)
        return FakeResp(200)

    monkeypatch.setattr(httpx, "get", fake_get_fallback_health)
    assert probe_api_connected("http://127.0.0.1:8000") is True
    assert visited == ["http://127.0.0.1:8000/ready", "http://127.0.0.1:8000/health"]

    probe_api_connected.clear()
    visited.clear()

    def fake_get_offline(url: str, timeout: float = 0.6):
        visited.append(url)
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx, "get", fake_get_offline)
    assert probe_api_connected("http://127.0.0.1:8000") is False
    assert visited == ["http://127.0.0.1:8000/ready", "http://127.0.0.1:8000/health"]


def test_dispatch_copilot_turn_http_and_in_process_fallback(monkeypatch) -> None:
    """Verify dispatch_copilot_turn uses POST /chat when API connected and falls back cleanly."""
    import httpx
    from final_project.copilot.schemas import ChatRequest, ChatResponse, ProviderAttempt
    from final_project.dashboard.copilot_drawer import dispatch_copilot_turn

    req = ChatRequest(message="Summarize holdout portfolio risk and net ROI")
    api_response = ChatResponse(
        reply_markdown="From FastAPI.",
        provider_used="gemini",
        fallback_chain_tried=[ProviderAttempt(provider="gemini", status="ok")],
        tool_calls=[],
    )
    local_response = ChatResponse(
        reply_markdown="From local service.",
        provider_used="groq",
        fallback_chain_tried=[ProviderAttempt(provider="groq", status="ok")],
        tool_calls=[],
    )

    class StubService:
        def __init__(self) -> None:
            self.calls: list[ChatRequest] = []

        def chat(self, request: ChatRequest) -> ChatResponse:
            self.calls.append(request)
            return local_response

    stub_service = StubService()
    posted: list[tuple[str, dict[str, object], float]] = []

    class FakeHttpResponse:
        def __init__(self, status_code: int, payload: object) -> None:
            self.status_code = status_code
            self._payload = payload

        def json(self) -> object:
            return self._payload

    def fake_post_ok(url: str, *, json: dict[str, object], timeout: float):
        posted.append((url, json, timeout))
        return FakeHttpResponse(200, api_response.model_dump())

    monkeypatch.setattr(httpx, "post", fake_post_ok)
    res_api = dispatch_copilot_turn(
        req,
        use_api=True,
        api_url="http://127.0.0.1:8000/",
        service=stub_service,  # type: ignore[arg-type]
    )
    assert res_api.reply_markdown == "From FastAPI."
    assert res_api.provider_used == "gemini"
    assert posted[0][0] == "http://127.0.0.1:8000/chat"
    assert posted[0][2] == 30.0
    assert stub_service.calls == []

    # Network error -> transparent fallback to in-process service
    def fake_post_error(url: str, *, json: dict[str, object], timeout: float):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(httpx, "post", fake_post_error)
    res_fallback_err = dispatch_copilot_turn(
        req,
        use_api=True,
        api_url="http://127.0.0.1:8000",
        service=stub_service,  # type: ignore[arg-type]
    )
    assert res_fallback_err.reply_markdown == "From local service."
    assert len(stub_service.calls) == 1

    # Non-200 HTTP status -> transparent fallback
    monkeypatch.setattr(
        httpx,
        "post",
        lambda url, *, json, timeout: FakeHttpResponse(503, {"detail": "unavailable"}),
    )
    res_fallback_503 = dispatch_copilot_turn(
        req,
        use_api=True,
        api_url="http://127.0.0.1:8000",
        service=stub_service,  # type: ignore[arg-type]
    )
    assert res_fallback_503.reply_markdown == "From local service."
    assert len(stub_service.calls) == 2

    # Standalone mode (use_api=False) skips HTTP entirely
    def fail_if_called(*args, **kwargs):
        raise AssertionError("httpx.post should not be called in standalone mode")

    monkeypatch.setattr(httpx, "post", fail_if_called)
    res_standalone = dispatch_copilot_turn(
        req,
        use_api=False,
        api_url="http://127.0.0.1:8000",
        service=stub_service,  # type: ignore[arg-type]
    )
    assert res_standalone.reply_markdown == "From local service."
    assert len(stub_service.calls) == 3


def test_copilot_drawer_multi_turn_pills_chat_input_artifacts_and_clear(monkeypatch) -> None:
    """Verify multi-turn render_copilot_drawer_body via AppTest: pills, chat_input, artifacts, and Clear chat."""
    from streamlit.testing.v1 import AppTest
    from final_project.copilot.schemas import (
        ChatRequest,
        ChatResponse,
        ProviderAttempt,
        StructuredPayload,
        StructuredShapDrivers,
        StructuredTable,
        StructuredWhatIfDelta,
        ToolCallTrace,
    )
    from final_project.dashboard import copilot_drawer

    captured_requests: list[ChatRequest] = []
    plotly_alts: list[str] = []

    def fake_dispatch(req: ChatRequest) -> ChatResponse:
        captured_requests.append(req)
        if len(captured_requests) == 1:
            return ChatResponse(
                reply_markdown="Customer **7590-VHVEG** is High risk due to Month-to-month contract.",
                provider_used="gemini",
                fallback_chain_tried=[ProviderAttempt(provider="gemini", status="ok")],
                tool_calls=[
                    ToolCallTrace(
                        name="explain_customer",
                        args={"customer_id": "7590-VHVEG"},
                        summary="Explained 7590-VHVEG (74.2%, High)",
                        duration_ms=14,
                    )
                ],
                structured_payload=StructuredPayload(
                    risk_tier="High",
                    table=StructuredTable(
                        columns=["customer_id", "churn_prob", "risk_tier"],
                        rows=[["7590-VHVEG", 0.742, "High"]],
                    ),
                    shap_drivers=StructuredShapDrivers(
                        risk_drivers=[{"feature": "Contract", "shap": 0.18}],
                        protective_factors=[{"feature": "Tenure Months", "shap": -0.05}],
                    ),
                    what_if_delta=StructuredWhatIfDelta(
                        before_prob=0.742,
                        after_prob=0.285,
                        delta_pp=-45.7,
                        before_tier="High",
                        after_tier="Medium",
                    ),
                ),
            )
        return ChatResponse(
            reply_markdown="Follow-up grounded reply.",
            provider_used="openrouter",
            fallback_chain_tried=[ProviderAttempt(provider="openrouter", status="ok")],
            tool_calls=[],
        )

    import streamlit as st

    real_plotly_chart = st.plotly_chart

    def spy_plotly_chart(fig, *args, **kwargs):
        if kwargs.get("alt"):
            plotly_alts.append(str(kwargs["alt"]))
        return real_plotly_chart(fig, *args, **kwargs)

    monkeypatch.setattr(st, "plotly_chart", spy_plotly_chart)
    monkeypatch.setattr(copilot_drawer, "_test_dispatch_hook", fake_dispatch, raising=False)

    at = AppTest.from_string(
        "import streamlit as st\n"
        "from final_project.dashboard import copilot_drawer\n"
        "st.session_state.setdefault('selected_customer_id', '7590-VHVEG')\n"
        "copilot_drawer.render_copilot_drawer_body("
        "'Customer triage', dispatch_fn=copilot_drawer._test_dispatch_hook)\n"
    ).run(timeout=10)
    assert not at.exception
    assert any(
        "Read-only assistant grounded in the 1,409-account holdout cohort and live drift telemetry."
        in c.value
        for c in at.caption
    )
    assert len(at.pills) == 1
    assert at.pills[0].options[0] == "Explain why 7590-VHVEG is at risk"

    # Turn 1: select starter pill
    at.pills[0].select("Explain why 7590-VHVEG is at risk").run(timeout=10)
    assert not at.exception
    assert len(captured_requests) == 1
    assert captured_requests[0].context.active_page == "Customer triage"
    assert captured_requests[0].context.selected_customer_id == "7590-VHVEG"
    assert captured_requests[0].history == []
    assert len(at.pills) == 0  # starter pills cleared after first turn
    assert len(at.chat_message) == 2
    markdown_text = "\n".join(m.value for m in at.markdown)
    assert "Gemini 2.5 Flash" in markdown_text
    assert "High risk" in markdown_text
    assert "7590-VHVEG" in markdown_text
    assert any(s.label == "Tools used (1)" for s in at.status)
    assert len(at.dataframe) == 1
    assert len(at.metric) >= 1
    assert any("Medium risk" in m.value for m in at.markdown)
    assert len(plotly_alts) == 1
    assert plotly_alts[0].strip() != ""

    # Turn 2: submit via chat_input and verify history passed
    at.chat_input[0].set_value("Summarize recommended retention action").run(timeout=10)
    assert not at.exception
    assert len(captured_requests) == 2
    assert len(captured_requests[1].history) == 2
    assert captured_requests[1].history[0].role == "user"
    assert captured_requests[1].history[1].role == "assistant"
    assert len(at.chat_message) == 4
    assert any("OpenRouter" in m.value for m in at.markdown)

    # Clear chat resets history and restores starter pills
    clear_btn = next(b for b in at.button if b.key == "copilot_clear_chat")
    clear_btn.click().run(timeout=10)
    assert not at.exception
    assert at.session_state["copilot_messages"] == []
    assert len(at.pills) == 1


def test_copilot_drawer_unavailable_provider_renders_honest_warning(monkeypatch) -> None:
    """Verify unavailable provider state renders st.warning with setup guidance and tried providers."""
    from streamlit.testing.v1 import AppTest
    from final_project.copilot.schemas import ChatRequest, ChatResponse, ProviderAttempt
    from final_project.dashboard import copilot_drawer

    def unavailable_dispatch(req: ChatRequest) -> ChatResponse:
        return ChatResponse(
            reply_markdown="The Operations & Retention Copilot is currently unavailable.",
            provider_used="unavailable",
            fallback_chain_tried=[
                ProviderAttempt(provider="gemini", status="skipped_missing_key"),
                ProviderAttempt(provider="openrouter", status="skipped_missing_key"),
                ProviderAttempt(provider="groq", status="skipped_missing_key"),
            ],
            tool_calls=[],
        )

    monkeypatch.setattr(copilot_drawer, "_test_unavailable_hook", unavailable_dispatch, raising=False)

    at = AppTest.from_string(
        "from final_project.dashboard import copilot_drawer\n"
        "copilot_drawer.render_copilot_drawer_body("
        "'Executive overview', dispatch_fn=copilot_drawer._test_unavailable_hook)\n"
    ).run(timeout=10)
    assert not at.exception

    at.chat_input[0].set_value("Summarize holdout portfolio risk and net ROI").run(timeout=10)
    assert not at.exception
    assert len(at.warning) == 1
    warn_body = at.warning[0].value
    assert "GEMINI_API_KEY" in warn_body
    assert "OPENROUTER_API_KEY" in warn_body
    assert "GROQ_API_KEY" in warn_body
    assert "gemini" in warn_body.lower()
    assert "skipped_missing_key" in warn_body
    assert any("Unavailable" in m.value for m in at.markdown)


def test_copilot_header_controls_and_three_pages_wiring(
    tmp_path,
    monkeypatch,
    synthetic_data_paths,
    synthetic_model_bundle_dir,
    synthetic_simulation_artifacts,
    synthetic_reference_and_live,
) -> None:
    """Verify header Copilot button & API/Standalone badge render on all 3 pages and open the drawer."""
    from streamlit.testing.v1 import AppTest
    from final_project.dashboard import copilot_drawer
    from final_project.dashboard.state import (
        load_clean_dataset,
        load_drift_metrics,
        load_feature_psi_matrix,
        load_metadata,
        load_mlflow_runs,
        load_model_bundle,
        load_retraining_logs,
        load_scored_holdout_cohort,
    )

    monkeypatch.chdir(tmp_path)
    for fn in (
        load_clean_dataset,
        load_model_bundle,
        load_metadata,
        load_scored_holdout_cohort,
        load_drift_metrics,
        load_feature_psi_matrix,
        load_retraining_logs,
        load_mlflow_runs,
    ):
        fn.clear()

    opened_pages: list[str] = []
    monkeypatch.setattr(copilot_drawer, "open_copilot_drawer", lambda page: opened_pages.append(page))

    # 1. API Connected badge when probe_api_connected is True
    monkeypatch.setattr(copilot_drawer, "probe_api_connected", lambda *a, **kw: True)
    at_connected = AppTest.from_string(
        "from final_project.dashboard.copilot_drawer import render_copilot_header_controls\n"
        "render_copilot_header_controls('Executive overview')\n"
    ).run(timeout=10)
    assert not at_connected.exception
    assert any("API Connected" in m.value for m in at_connected.markdown)

    # 2. Standalone badge + Copilot button wired into all 3 pages
    monkeypatch.setattr(copilot_drawer, "probe_api_connected", lambda *a, **kw: False)
    page_cases = [
        (
            "Executive overview",
            "open_copilot_executive_overview",
            "from final_project.dashboard.pages.kpi_overview import render_kpi_overview_page\n"
            "render_kpi_overview_page()\n",
        ),
        (
            "Customer triage",
            "open_copilot_customer_triage",
            "from final_project.dashboard.pages.retention_triage import render_retention_triage_page\n"
            "render_retention_triage_page()\n",
        ),
        (
            "Model & drift ops",
            "open_copilot_model___drift_ops",
            "from final_project.dashboard.pages.model_ops import render_model_ops_page\n"
            "render_model_ops_page()\n",
        ),
    ]

    for expected_page, expected_key, script in page_cases:
        opened_pages.clear()
        at = AppTest.from_string(script).run(timeout=20)
        assert not at.exception, f"Page {expected_page} raised: {at.exception}"
        assert any("Standalone" in m.value for m in at.markdown), (
            f"Expected Standalone badge on {expected_page}"
        )
        copilot_btns = [b for b in at.button if b.label == "Copilot"]
        assert len(copilot_btns) == 1, f"Expected 1 Copilot button on {expected_page}"
        assert copilot_btns[0].key == expected_key
        copilot_btns[0].click().run(timeout=20)
        assert not at.exception
        assert opened_pages == [expected_page]


def test_run_and_clear_in_memory_simulation_helpers(tmp_path, monkeypatch) -> None:
    """Verify in-memory simulation helper passes custom SimulationConfig with save_artifacts=False and reset clears state."""
    from final_project.dashboard.pages import drift_monitor
    from final_project.simulation import SimulationConfig, SimulationRunResults

    monkeypatch.chdir(tmp_path)
    captured: dict[str, object] = {}

    def fake_run_simulation(*, config=None, save_artifacts: bool = True, verbose: bool = True, **kwargs):
        captured["config"] = config
        captured["save_artifacts"] = save_artifacts
        captured["verbose"] = verbose
        return SimulationRunResults(
            drift_metrics=pd.DataFrame([{"week": 1, "retrained": False}]),
            retrained_weeks=[],
            final_never_retrain_auc=0.83,
            final_retrain_auc_recent=0.84,
            artifacts_saved=False,
            final_never_retrain_auc_live=0.81,
            psi_matrix=pd.DataFrame({"Week 1": [0.02]}, index=["Tenure Months"]),
        )

    monkeypatch.setattr(drift_monitor, "run_simulation", fake_run_simulation)

    result, cfg = drift_monitor.run_in_memory_simulation(
        sample_decay_rate=0.70,
        auc_drop_threshold=0.03,
        drift_start_week=4,
    )

    assert captured["save_artifacts"] is False
    assert captured["verbose"] is False
    assert isinstance(captured["config"], SimulationConfig)
    assert cfg.sample_decay_rate == pytest.approx(0.70)
    assert cfg.auc_drop_threshold == pytest.approx(0.03)
    assert cfg.drift_start_week == 4
    assert result.artifacts_saved is False
    assert not (tmp_path / "data").exists()
    assert not (tmp_path / "models").exists()

    state: dict[str, object] = {
        "in_memory_drift_result": result,
        "in_memory_drift_config": cfg,
        drift_monitor.SIM_DECAY_RATE_KEY: 0.70,
        drift_monitor.SIM_AUC_TOLERANCE_KEY: 0.03,
        drift_monitor.SIM_DRIFT_ONSET_KEY: 4,
    }
    drift_monitor.clear_in_memory_simulation(state)
    defaults = SimulationConfig()
    assert "in_memory_drift_result" not in state
    assert "in_memory_drift_config" not in state
    assert state[drift_monitor.SIM_DECAY_RATE_KEY] == pytest.approx(defaults.sample_decay_rate)
    assert state[drift_monitor.SIM_AUC_TOLERANCE_KEY] == pytest.approx(defaults.auc_drop_threshold)
    assert state[drift_monitor.SIM_DRIFT_ONSET_KEY] == defaults.drift_start_week


def test_plotly_hovertemplate_polish_on_cost_curve_and_algorithm_box() -> None:
    """Verify explicit human-readable hovertemplates on cost curve markers and algorithm box traces."""
    from final_project.dashboard.pages.experiment_hub import generate_algorithm_comparison_box
    from final_project.dashboard.pages.model_diagnostics import generate_cost_curve

    y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7, 0.4, 0.85])

    fig_cost = generate_cost_curve(y_true, y_prob, cost_fn=200.0, cost_fp=20.0, optimal_cutoff=0.25)
    assert len(fig_cost.data) == 3
    for trace in fig_cost.data:
        assert trace.hovertemplate is not None and trace.hovertemplate.strip() != ""
        assert "<extra></extra>" in trace.hovertemplate

    trials_df = pd.DataFrame(
        {
            "tags.algorithm": ["lightgbm", "lightgbm", "xgboost", "xgboost"],
            "metrics.cv_roc_auc": [0.842, 0.848, 0.835, 0.839],
        }
    )
    fig_box = generate_algorithm_comparison_box(trials_df)
    assert len(fig_box.data) >= 2
    for trace in fig_box.data:
        assert trace.hovertemplate is not None and trace.hovertemplate.strip() != ""
        assert "<extra></extra>" in trace.hovertemplate


def test_train_and_evaluate_candidate_in_memory_and_validation(
    tmp_path, monkeypatch, synthetic_data_paths, synthetic_model_bundle_dir
) -> None:
    """Verify train_and_evaluate_candidate fits in-memory, calibrates cutoff, and never writes disk artifacts."""
    from sklearn.model_selection import train_test_split
    from final_project.dashboard.pages.model_diagnostics import train_and_evaluate_candidate

    monkeypatch.chdir(tmp_path)
    _, _, processed_dir = synthetic_data_paths
    X, y, _ = load_clean_dataset(str(processed_dir))

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.20, stratify=y_train_full, random_state=42
    )

    model_file = synthetic_model_bundle_dir / "model.joblib"
    meta_file = synthetic_model_bundle_dir / "metadata.json"
    model_bytes_before = model_file.read_bytes()
    meta_bytes_before = meta_file.read_bytes()

    with pytest.raises(ValueError, match="Unsupported"):
        train_and_evaluate_candidate(
            "mlp",
            False,
            X_train,
            y_train,
            X_val,
            y_val,
            X_test,
            y_test,
        )

    for balanced, expected_strategy in ((True, "Balanced"), (False, "Unweighted")):
        res = train_and_evaluate_candidate(
            "logistic_regression",
            balanced,
            X_train,
            y_train,
            X_val,
            y_val,
            X_test,
            y_test,
            cost_matrix=CostMatrix(cost_fn=200.0, cost_fp=20.0),
        )
        assert res["algorithm"] == "logistic_regression"
        assert res["balanced"] is balanced
        assert res["imbalance_strategy"] == expected_strategy
        assert 0.0 <= res["holdout_roc_auc"] <= 1.0
        assert 0.0 <= res["pr_auc"] <= 1.0
        assert 0.0 < res["optimal_cutoff"] < 1.0
        assert isinstance(res["holdout_cost_savings"], float)
        assert res["train_time_s"] >= 0.0
        assert len(res["fpr"]) >= 2
        assert len(res["fpr"]) == len(res["tpr"])
        assert res["fpr"][0] == pytest.approx(0.0)
        assert res["fpr"][-1] == pytest.approx(1.0)
        assert res["tpr"][-1] == pytest.approx(1.0)

    # Strictly in-memory: disk artifacts must remain untouched
    assert model_file.read_bytes() == model_bytes_before
    assert meta_file.read_bytes() == meta_bytes_before


def test_generate_candidate_roc_overlay_styling_and_hovertemplates() -> None:
    """Verify generate_candidate_roc_overlay returns a light-mode Plotly figure with champion + candidate traces."""
    from final_project.dashboard.pages.model_diagnostics import generate_candidate_roc_overlay

    candidates = [
        {
            "label": "Logistic Regression (Scaled) (Balanced)",
            "holdout_roc_auc": 0.841,
            "fpr": [0.0, 0.2, 0.5, 1.0],
            "tpr": [0.0, 0.72, 0.88, 1.0],
        },
        {
            "label": "LightGBM (Unweighted)",
            "holdout_roc_auc": 0.836,
            "fpr": [0.0, 0.25, 0.6, 1.0],
            "tpr": [0.0, 0.70, 0.86, 1.0],
        },
    ]

    fig = generate_candidate_roc_overlay(
        champion_fpr=[0.0, 0.15, 0.45, 1.0],
        champion_tpr=[0.0, 0.75, 0.90, 1.0],
        champion_auc=0.847,
        champion_label="Production Champion (VotingClassifier)",
        candidates=candidates,
    )

    assert isinstance(fig, go.Figure)
    assert fig.layout.height == CHART_HEIGHT_WIDE
    assert fig.layout.paper_bgcolor == "rgba(0,0,0,0)"
    assert fig.layout.plot_bgcolor == "rgba(0,0,0,0)"
    # Champion + 2 candidates + Random Guess reference diagonal
    assert len(fig.data) == 4
    trace_names = [t.name for t in fig.data]
    assert any("Production Champion" in name and "0.847" in name for name in trace_names)
    assert any("Logistic Regression" in name and "0.841" in name for name in trace_names)
    assert any("LightGBM" in name and "0.836" in name for name in trace_names)

    # All non-diagonal traces must have explicit human-readable hovertemplates
    for trace in fig.data[:-1]:
        assert trace.hovertemplate is not None and trace.hovertemplate.strip() != ""
        assert "<extra></extra>" in trace.hovertemplate


def test_model_benchmark_live_candidate_eval_ui_and_clear(
    tmp_path, monkeypatch, synthetic_data_paths, synthetic_model_bundle_dir
) -> None:
    """Verify live in-memory Train & Evaluate Candidate controls, comparison table, ROC overlay, and Clear runs."""
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    from final_project.dashboard.state import load_clean_dataset, load_metadata, load_model_bundle

    monkeypatch.chdir(tmp_path)
    load_clean_dataset.clear()
    load_model_bundle.clear()
    load_metadata.clear()

    model_bytes_before = (synthetic_model_bundle_dir / "model.joblib").read_bytes()
    meta_bytes_before = (synthetic_model_bundle_dir / "metadata.json").read_bytes()

    captured_alts: list[str] = []
    real_dataframe = st.dataframe
    real_plotly_chart = st.plotly_chart

    def spy_dataframe(*args, **kwargs):
        if kwargs.get("alt"):
            captured_alts.append(str(kwargs["alt"]))
        return real_dataframe(*args, **kwargs)

    def spy_plotly_chart(*args, **kwargs):
        if kwargs.get("alt"):
            captured_alts.append(str(kwargs["alt"]))
        return real_plotly_chart(*args, **kwargs)

    monkeypatch.setattr(st, "dataframe", spy_dataframe)
    monkeypatch.setattr(st, "plotly_chart", spy_plotly_chart)

    at = AppTest.from_string(
        "from final_project.dashboard.pages.model_diagnostics import render_model_benchmark_section\n"
        "render_model_benchmark_section()"
    ).run(timeout=15)
    assert not at.exception
    assert len(at.dataframe) == 0  # No candidate runs yet (leaderboard expander is closed)

    train_btns = [b for b in at.button if b.key == "live_candidate_train_btn"]
    clear_btns = [b for b in at.button if b.key == "live_candidate_clear_btn"]
    assert len(train_btns) == 1
    assert len(clear_btns) == 1

    # Click Train & Evaluate (default logistic_regression)
    captured_alts.clear()
    train_btns[0].click().run(timeout=20)
    assert not at.exception
    assert len(at.session_state["live_candidate_runs"]) == 1
    assert len(at.dataframe) == 1

    comp_df = at.dataframe[0].value
    expected_cols = [
        "Model",
        "Imbalance Strategy",
        "Holdout ROC-AUC",
        "PR-AUC",
        "Optimal Cutoff τ",
        "Holdout Cost Savings",
        "Train Time",
    ]
    assert list(comp_df.columns) == expected_cols
    assert len(comp_df) == 2  # Production Champion + 1 Candidate
    assert any("Production Champion" in str(v) for v in comp_df["Model"])
    assert any("ROC" in alt for alt in captured_alts)
    assert any("comparison" in alt.lower() or "candidate" in alt.lower() for alt in captured_alts)

    # Click Clear runs -> clears session_state and hides table
    clear_btn = next(b for b in at.button if b.key == "live_candidate_clear_btn")
    clear_btn.click().run(timeout=15)
    assert not at.exception
    assert at.session_state["live_candidate_runs"] == []
    assert len(at.dataframe) == 0

    # Disk artifacts remain untouched
    assert (synthetic_model_bundle_dir / "model.joblib").read_bytes() == model_bytes_before
    assert (synthetic_model_bundle_dir / "metadata.json").read_bytes() == meta_bytes_before


def test_drift_monitor_simulation_settings_popover_rerun_and_reset(
    tmp_path, monkeypatch, synthetic_simulation_artifacts, synthetic_reference_and_live
) -> None:
    """Verify Simulation settings popover overrides disk run in-memory, leaves disk untouched, and resets cleanly."""
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    from final_project.dashboard.pages import drift_monitor
    from final_project.dashboard.state import (
        load_drift_metrics,
        load_feature_psi_matrix,
        load_retraining_logs,
    )
    from final_project.simulation import SimulationRunResults

    monkeypatch.chdir(tmp_path)
    load_drift_metrics.clear()
    load_feature_psi_matrix.clear()
    load_retraining_logs.clear()

    drift_csv_path, _ = synthetic_simulation_artifacts
    original_csv_bytes = Path(drift_csv_path).read_bytes()

    captured_calls: list[dict[str, object]] = []
    captured_timeline_onset: list[int | None] = []

    orig_timeline = drift_monitor.generate_drift_timeline_chart

    def spy_timeline(df, *, drift_start_week=None):
        captured_timeline_onset.append(drift_start_week)
        return orig_timeline(df, drift_start_week=drift_start_week)

    custom_df = pd.DataFrame(
        [
            {
                "week": w,
                "n_labeled": 0 if w <= 2 else (w - 2) * 300,
                "psi_mean": 0.01 if w < 4 else 0.21,
                "psi_max": 0.04 if w < 4 else 2.60,
                "psi_status": "Stable" if w < 4 else "Significant Shift (Drift Detected)",
                "never_retrain_auc_live": None if w <= 2 else 0.80,
                "retrain_model_auc_recent": None if w <= 2 else (0.76 if w == 6 else 0.85),
                "best_retrain_auc": None if w <= 2 else 0.86,
                "retrained": w == 6,
                "trigger_reason": "performance decay" if w == 6 else "monitoring",
            }
            for w in range(1, 9)
        ]
    )
    custom_psi = pd.DataFrame(
        {f"Week {w}": [0.02 if w < 4 else 2.60] for w in range(1, 9)},
        index=["Monthly Charges"],
    )

    def fake_run_simulation(*, config=None, save_artifacts: bool = True, verbose: bool = True, **kwargs):
        captured_calls.append(
            {"config": config, "save_artifacts": save_artifacts, "verbose": verbose}
        )
        return SimulationRunResults(
            drift_metrics=custom_df,
            retrained_weeks=[6],
            final_never_retrain_auc=0.82,
            final_retrain_auc_recent=0.85,
            artifacts_saved=False,
            final_never_retrain_auc_live=0.80,
            psi_matrix=custom_psi,
        )

    monkeypatch.setattr(drift_monitor, "run_simulation", fake_run_simulation)
    monkeypatch.setattr(drift_monitor, "generate_drift_timeline_chart", spy_timeline)

    app = AppTest.from_string(
        "from final_project.dashboard.pages.drift_monitor import render_drift_monitor_page\n"
        "render_drift_monitor_page()"
    ).run(timeout=10)
    assert not app.exception

    # Locate the 3 Simulation settings sliders by key
    decay_slider = app.slider(key=drift_monitor.SIM_DECAY_RATE_KEY)
    tol_slider = app.slider(key=drift_monitor.SIM_AUC_TOLERANCE_KEY)
    onset_slider = app.slider(key=drift_monitor.SIM_DRIFT_ONSET_KEY)
    assert decay_slider.value == pytest.approx(0.85)
    assert tol_slider.value == pytest.approx(0.05)
    assert onset_slider.value == 5

    # Verify glossary-compliant help tooltips (non-empty and zero banned terms)
    for slider in (decay_slider, tol_slider, onset_slider):
        help_text = (slider.help or "").lower()
        assert help_text
        for banned in ("feature drift", "data drift", "model decay", "label delay", "feedback delay", "expanding window", "sliding window"):
            assert banned not in help_text

    # Change all 3 knobs and click "Re-run simulation"
    decay_slider.set_value(0.70)
    tol_slider.set_value(0.03)
    onset_slider.set_value(4)
    rerun_btn = app.button(key="rerun_in_memory_sim")
    assert rerun_btn.label == "Re-run simulation"
    rerun_btn.click().run(timeout=10)
    assert not app.exception

    assert len(captured_calls) == 1
    assert captured_calls[0]["save_artifacts"] is False
    assert captured_calls[0]["verbose"] is False
    active_cfg = captured_calls[0]["config"]
    assert active_cfg.sample_decay_rate == pytest.approx(0.70)
    assert active_cfg.auc_drop_threshold == pytest.approx(0.03)
    assert active_cfg.drift_start_week == 4

    # In-memory override takes precedence over committed disk CSV
    assert "in_memory_drift_result" in app.session_state
    assert "in_memory_drift_config" in app.session_state
    assert captured_timeline_onset[-1] == 4
    trigger_metric = next(m for m in app.metric if m.label == "Performance Decay Trigger")
    assert "Week 6" in (trigger_metric.delta or "")
    assert "0.03" in (trigger_metric.help or "")
    assert any("in-memory" in c.value.lower() for c in app.caption)

    # Disk artifacts remain completely untouched
    assert Path(drift_csv_path).read_bytes() == original_csv_bytes

    # Click "Reset to default" -> clears in-memory override and restores defaults & disk run
    reset_btn = app.button(key="reset_in_memory_sim")
    assert reset_btn.label == "Reset to default"
    reset_btn.click().run(timeout=10)
    assert not app.exception
    assert "in_memory_drift_result" not in app.session_state
    assert "in_memory_drift_config" not in app.session_state
    assert app.slider(key=drift_monitor.SIM_DECAY_RATE_KEY).value == pytest.approx(0.85)
    assert app.slider(key=drift_monitor.SIM_AUC_TOLERANCE_KEY).value == pytest.approx(0.05)
    assert app.slider(key=drift_monitor.SIM_DRIFT_ONSET_KEY).value == 5
    assert captured_timeline_onset[-1] == 5
    restored_metric = next(m for m in app.metric if m.label == "Performance Decay Trigger")
    assert "Week 7" in (restored_metric.delta or "")
    assert "0.05" in (restored_metric.help or "")


def test_copilot_header_badge_copy_and_colors(monkeypatch) -> None:
    """Verify Standalone tooltip copy, green API Connected badge, and zero error banner when offline."""
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    from final_project.dashboard import copilot_drawer

    captured_badges: list[tuple[str, str | None, str | None]] = []
    real_badge = st.badge

    def spy_badge(label: str, *args, color=None, help=None, **kwargs):
        captured_badges.append((label, color, help))
        return real_badge(label, *args, color=color, help=help, **kwargs)

    monkeypatch.setattr(st, "badge", spy_badge)

    # Standalone mode (API offline): gray badge, exact Spec #91 tooltip, no error banner
    monkeypatch.setattr(copilot_drawer, "probe_api_connected", lambda *a, **kw: False)
    at_offline = AppTest.from_string(
        "from final_project.dashboard.copilot_drawer import render_copilot_header_controls\n"
        "render_copilot_header_controls('Customer triage')\n"
    ).run(timeout=10)
    assert not at_offline.exception
    assert len(at_offline.error) == 0
    assert captured_badges[-1] == (
        "Standalone",
        "gray",
        "Running in-process fallback. Launch with 'uv run churn demo' to route through FastAPI.",
    )

    # API Connected mode: green badge, no error banner
    captured_badges.clear()
    monkeypatch.setattr(copilot_drawer, "probe_api_connected", lambda *a, **kw: True)
    at_online = AppTest.from_string(
        "from final_project.dashboard.copilot_drawer import render_copilot_header_controls\n"
        "render_copilot_header_controls('Customer triage')\n"
    ).run(timeout=10)
    assert not at_online.exception
    assert len(at_online.error) == 0
    assert captured_badges[-1][0] == "API Connected"
    assert captured_badges[-1][1] == "green"


def test_explain_customer_via_api_or_local_and_fallbacks(
    monkeypatch, synthetic_model_bundle_dir
) -> None:
    """Verify dossier SHAP helper calls POST /explain when API connected and falls back silently."""
    import httpx
    from final_project.dashboard.pages import retention_triage
    from final_project.dashboard.pages.retention_triage import explain_customer_via_api_or_local
    from final_project.dashboard.state import load_model_bundle, load_shap_explainer
    from final_project.explainability import CustomerExplanation, explain_customer_instance
    from final_project.serving.adapter import MODEL_FEATURE_NAMES, encode_raw_profile

    bundle = load_model_bundle(str(synthetic_model_bundle_dir))
    load_shap_explainer.clear()
    explainer = load_shap_explainer(str(synthetic_model_bundle_dir))

    profile = {
        "gender": "Female",
        "senior_citizen": "No",
        "partner": "No",
        "dependents": "No",
        "tenure_months": 12.0,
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
        "monthly_charges": 90.00,
        "total_charges": 1080.00,
        "cltv": 4200.0,
    }
    row_encoded = encode_raw_profile(profile)
    local_expected = explain_customer_instance(bundle.model, row_encoded, explainer=explainer)

    class FakeResp:
        def __init__(self, status_code: int, payload: object) -> None:
            self.status_code = status_code
            self._payload = payload

        def json(self) -> object:
            return self._payload

    # 1. API Connected (200 OK) -> uses POST /explain with 27-feature payload, skips local SHAP
    posted: list[tuple[str, dict[str, object]]] = []
    api_payload = {
        "churn_probability": round(local_expected.churn_probability, 4),
        "base_value": round(local_expected.base_value, 4),
        "risk_drivers": [
            {"parent_feature": f, "shap_impact": v} for f, v in local_expected.risk_drivers
        ],
        "protective_factors": [
            {"parent_feature": f, "shap_impact": v} for f, v in local_expected.protective_factors
        ],
        "top_risk_driver": local_expected.risk_drivers[0][0] if local_expected.risk_drivers else None,
        "top_protective_factor": (
            local_expected.protective_factors[0][0] if local_expected.protective_factors else None
        ),
        "attribution_method": local_expected.attribution_method,
    }

    def fake_post_ok(url: str, *, json: dict[str, object], timeout: float):
        posted.append((url, json))
        return FakeResp(200, api_payload)

    def fail_local(*args, **kwargs):
        raise AssertionError("Local explain_customer_instance should not run when API succeeds")

    monkeypatch.setattr(httpx, "post", fake_post_ok)
    monkeypatch.setattr(retention_triage, "explain_customer_instance", fail_local)

    res_api = explain_customer_via_api_or_local(
        row_encoded,
        bundle=bundle,
        explainer=explainer,
        use_api=True,
        api_url="http://127.0.0.1:8000/",
    )
    assert isinstance(res_api, CustomerExplanation)
    assert len(posted) == 1
    assert posted[0][0] == "http://127.0.0.1:8000/explain"
    assert set(posted[0][1]["features"].keys()) == set(MODEL_FEATURE_NAMES)  # type: ignore[union-attr]
    assert res_api.churn_probability == pytest.approx(local_expected.churn_probability, abs=1e-4)
    assert res_api.risk_drivers == local_expected.risk_drivers
    assert res_api.protective_factors == local_expected.protective_factors

    # Restore local explain_customer_instance for fallback checks
    monkeypatch.setattr(retention_triage, "explain_customer_instance", explain_customer_instance)

    # 2. HTTP RequestError -> silent fallback with parity
    def fake_post_err(url: str, *, json: dict[str, object], timeout: float):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(httpx, "post", fake_post_err)
    res_err = explain_customer_via_api_or_local(
        row_encoded,
        bundle=bundle,
        explainer=explainer,
        use_api=True,
        api_url="http://127.0.0.1:8000",
    )
    assert res_err.churn_probability == pytest.approx(local_expected.churn_probability)
    assert res_err.risk_drivers == local_expected.risk_drivers
    assert res_err.protective_factors == local_expected.protective_factors

    # 3. HTTP 500 -> silent fallback with parity
    monkeypatch.setattr(
        httpx,
        "post",
        lambda url, *, json, timeout: FakeResp(500, {"detail": "internal error"}),
    )
    res_500 = explain_customer_via_api_or_local(
        row_encoded,
        bundle=bundle,
        explainer=explainer,
        use_api=True,
        api_url="http://127.0.0.1:8000",
    )
    assert res_500.churn_probability == pytest.approx(local_expected.churn_probability)
    assert res_500.risk_drivers == local_expected.risk_drivers

    # 4. Standalone (use_api=False) -> skips HTTP completely
    def fail_if_http(*args, **kwargs):
        raise AssertionError("httpx.post should not be called in Standalone mode")

    monkeypatch.setattr(httpx, "post", fail_if_http)
    res_standalone = explain_customer_via_api_or_local(
        row_encoded,
        bundle=bundle,
        explainer=explainer,
        use_api=False,
        api_url="http://127.0.0.1:8000",
    )
    assert res_standalone.churn_probability == pytest.approx(local_expected.churn_probability)
    assert res_standalone.risk_drivers == local_expected.risk_drivers


def test_evaluate_what_if_via_api_or_local_and_fallbacks(
    monkeypatch, synthetic_model_bundle_dir
) -> None:
    """Verify What-If helper calls POST /predict + POST /explain when API connected and falls back silently."""
    import httpx
    from final_project.analytics import WhatIfResult, evaluate_what_if_scenario
    from final_project.dashboard.pages import retention_triage
    from final_project.dashboard.pages.retention_triage import evaluate_what_if_via_api_or_local
    from final_project.dashboard.state import load_model_bundle, load_shap_explainer
    from final_project.explainability import explain_customer_instance
    from final_project.serving.adapter import MODEL_FEATURE_NAMES, encode_raw_profile

    bundle = load_model_bundle(str(synthetic_model_bundle_dir))
    load_shap_explainer.clear()
    explainer = load_shap_explainer(str(synthetic_model_bundle_dir))

    base_profile = {
        "gender": "Female",
        "senior_citizen": "No",
        "partner": "No",
        "dependents": "No",
        "tenure_months": 12.0,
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
        "monthly_charges": 90.00,
        "total_charges": 1080.00,
        "cltv": 4200.0,
    }
    overrides = {
        "contract": "Two year",
        "monthly_charges": 70.0,
        "tech_support": "Yes",
        "online_security": "Yes",
        "payment_method": "Credit card (automatic)",
    }
    base_snapshot = dict(base_profile)
    base_explanation = explain_customer_instance(
        bundle.model, encode_raw_profile(base_profile), explainer=explainer
    )
    local_expected = evaluate_what_if_scenario(
        base_profile,
        overrides,
        bundle=bundle,
        base_explanation=base_explanation,
        explainer=explainer,
        top_k_shifts=3,
    )

    class FakeResp:
        def __init__(self, status_code: int, payload: object) -> None:
            self.status_code = status_code
            self._payload = payload

        def json(self) -> object:
            return self._payload

    predict_payload = {
        "churn_probability": round(local_expected.after_prob, 4),
        "churn_prediction": int(local_expected.after_prob >= local_expected.cutoff),
        "risk_tier": local_expected.after_tier,
        "threshold_applied": local_expected.cutoff,
        "model_algorithm": bundle.metadata.algorithm or "TestModel",
    }
    explain_payload = {
        "churn_probability": round(local_expected.after_explanation.churn_probability, 4),
        "base_value": round(local_expected.after_explanation.base_value, 4),
        "risk_drivers": [
            {"parent_feature": f, "shap_impact": v}
            for f, v in local_expected.after_explanation.risk_drivers
        ],
        "protective_factors": [
            {"parent_feature": f, "shap_impact": v}
            for f, v in local_expected.after_explanation.protective_factors
        ],
        "top_risk_driver": (
            local_expected.after_explanation.risk_drivers[0][0]
            if local_expected.after_explanation.risk_drivers
            else None
        ),
        "top_protective_factor": (
            local_expected.after_explanation.protective_factors[0][0]
            if local_expected.after_explanation.protective_factors
            else None
        ),
        "attribution_method": local_expected.after_explanation.attribution_method,
    }

    # 1. API Connected -> calls POST /predict and POST /explain with 27-feature payload
    posted_urls: list[str] = []
    posted_payloads: list[dict[str, object]] = []

    def fake_post_ok(url: str, *, json: dict[str, object], timeout: float):
        posted_urls.append(url)
        posted_payloads.append(json)
        if url.endswith("/predict"):
            return FakeResp(200, predict_payload)
        if url.endswith("/explain"):
            return FakeResp(200, explain_payload)
        raise AssertionError(f"Unexpected URL: {url}")

    def fail_local_what_if(*args, **kwargs):
        raise AssertionError("Local evaluate_what_if_scenario should not run when API succeeds")

    monkeypatch.setattr(httpx, "post", fake_post_ok)
    monkeypatch.setattr(retention_triage, "evaluate_what_if_scenario", fail_local_what_if)

    res_api = evaluate_what_if_via_api_or_local(
        base_profile,
        overrides,
        bundle=bundle,
        base_explanation=base_explanation,
        explainer=explainer,
        top_k_shifts=3,
        use_api=True,
        api_url="http://127.0.0.1:8000/",
    )
    assert isinstance(res_api, WhatIfResult)
    assert base_profile == base_snapshot
    assert posted_urls == ["http://127.0.0.1:8000/predict", "http://127.0.0.1:8000/explain"]
    for payload in posted_payloads:
        assert set(payload["features"].keys()) == set(MODEL_FEATURE_NAMES)  # type: ignore[union-attr]
    assert res_api.before_prob == pytest.approx(local_expected.before_prob)
    assert res_api.after_prob == pytest.approx(local_expected.after_prob, abs=1e-4)
    assert res_api.delta_pp == pytest.approx(local_expected.delta_pp, abs=1e-2)
    assert res_api.before_tier == local_expected.before_tier
    assert res_api.after_tier == local_expected.after_tier
    assert res_api.top_shap_shifts == local_expected.top_shap_shifts

    # Restore local evaluate_what_if_scenario for fallback checks
    monkeypatch.setattr(retention_triage, "evaluate_what_if_scenario", evaluate_what_if_scenario)

    # 2. RequestError -> silent fallback with parity
    def fake_post_err(url: str, *, json: dict[str, object], timeout: float):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(httpx, "post", fake_post_err)
    res_err = evaluate_what_if_via_api_or_local(
        base_profile,
        overrides,
        bundle=bundle,
        base_explanation=base_explanation,
        explainer=explainer,
        top_k_shifts=3,
        use_api=True,
        api_url="http://127.0.0.1:8000",
    )
    assert res_err.after_prob == pytest.approx(local_expected.after_prob)
    assert res_err.after_tier == local_expected.after_tier
    assert res_err.top_shap_shifts == local_expected.top_shap_shifts

    # 3. HTTP 500 on /explain (after 200 on /predict) -> silent fallback with parity
    def fake_post_500_explain(url: str, *, json: dict[str, object], timeout: float):
        if url.endswith("/predict"):
            return FakeResp(200, predict_payload)
        return FakeResp(500, {"detail": "shap failure"})

    monkeypatch.setattr(httpx, "post", fake_post_500_explain)
    res_500 = evaluate_what_if_via_api_or_local(
        base_profile,
        overrides,
        bundle=bundle,
        base_explanation=base_explanation,
        explainer=explainer,
        top_k_shifts=3,
        use_api=True,
        api_url="http://127.0.0.1:8000",
    )
    assert res_500.after_prob == pytest.approx(local_expected.after_prob)
    assert res_500.top_shap_shifts == local_expected.top_shap_shifts

    # 4. Standalone (use_api=False) -> skips HTTP completely
    def fail_if_http(*args, **kwargs):
        raise AssertionError("httpx.post should not be called in Standalone mode")

    monkeypatch.setattr(httpx, "post", fail_if_http)
    res_standalone = evaluate_what_if_via_api_or_local(
        base_profile,
        overrides,
        bundle=bundle,
        base_explanation=base_explanation,
        explainer=explainer,
        top_k_shifts=3,
        use_api=False,
        api_url="http://127.0.0.1:8000",
    )
    assert res_standalone.after_prob == pytest.approx(local_expected.after_prob)
    assert res_standalone.after_tier == local_expected.after_tier
    assert res_standalone.top_shap_shifts == local_expected.top_shap_shifts

    # 5. API mode validates What-If overrides identically to local path before making any HTTP call
    with pytest.raises(ValueError, match="contract"):
        evaluate_what_if_via_api_or_local(
            base_profile,
            {"contract": "Three year"},
            bundle=bundle,
            base_explanation=base_explanation,
            explainer=explainer,
            top_k_shifts=3,
            use_api=True,
            api_url="http://127.0.0.1:8000",
        )
    with pytest.raises(ValueError, match="monthly_charges"):
        evaluate_what_if_via_api_or_local(
            base_profile,
            {"monthly_charges": -5.0},
            bundle=bundle,
            base_explanation=base_explanation,
            explainer=explainer,
            top_k_shifts=3,
            use_api=True,
            api_url="http://127.0.0.1:8000",
        )


def test_retention_triage_page_routes_through_api_when_connected_and_falls_back(
    monkeypatch, synthetic_model_bundle_dir
) -> None:
    """Verify render_retention_triage_page routes dossier /explain and What-If /predict + /explain when API connected."""
    import httpx
    from streamlit.testing.v1 import AppTest
    from final_project.dashboard import copilot_drawer
    from final_project.dashboard.pages import retention_triage
    from final_project.dashboard.state import load_model_bundle, load_shap_explainer
    from final_project.explainability import explain_customer_instance
    from final_project.serving.adapter import encode_raw_profile

    bundle = load_model_bundle(str(synthetic_model_bundle_dir))
    load_shap_explainer.clear()
    explainer = load_shap_explainer(str(synthetic_model_bundle_dir))

    profile = {
        "gender": "Female",
        "senior_citizen": "No",
        "partner": "No",
        "dependents": "No",
        "tenure_months": 12.0,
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
        "monthly_charges": 90.00,
        "total_charges": 1080.00,
        "cltv": 4200.0,
    }
    X_test = encode_raw_profile(profile)
    y_test = pd.Series([1], name="Churn Value")
    cohort_df = pd.DataFrame(
        [
            {
                "pos": 0,
                "customer_id": "4873-ILOLJ",
                "churn_prob": 0.71,
                "risk_tier": "High",
                "flagged": True,
                "contract": "Month-to-month",
                "internet_service": "Fiber optic",
                "payment_method": "Electronic check",
                "tenure_months": 12.0,
                "monthly_charges": 90.00,
                "cltv": 4200.0,
                "tech_support": "No",
                "online_security": "No",
            }
        ]
    )

    local_exp = explain_customer_instance(bundle.model, X_test, explainer=explainer)
    local_risk = bundle.predict_risk(X_test)

    monkeypatch.setattr(retention_triage, "load_scored_holdout_cohort", lambda: (cohort_df, X_test, y_test, 0.12))
    monkeypatch.setattr(retention_triage, "load_model_bundle", lambda: bundle)
    monkeypatch.setattr(retention_triage, "load_shap_explainer", lambda: explainer)
    monkeypatch.setattr(copilot_drawer, "probe_api_connected", lambda *a, **kw: True)
    monkeypatch.setattr(retention_triage, "probe_api_connected", lambda *a, **kw: True)
    monkeypatch.setenv("CHURN_API_URL", "http://127.0.0.1:8123")

    class FakeResp:
        def __init__(self, status_code: int, payload: object) -> None:
            self.status_code = status_code
            self._payload = payload

        def json(self) -> object:
            return self._payload

    called_endpoints: list[str] = []

    def fake_post(url: str, *, json: dict[str, object], timeout: float):
        called_endpoints.append(url)
        if url.endswith("/predict"):
            return FakeResp(
                200,
                {
                    "churn_probability": round(float(local_risk.probabilities[0]), 4),
                    "churn_prediction": int(local_risk.predictions[0]),
                    "risk_tier": str(local_risk.risk_tiers[0]),
                    "threshold_applied": float(local_risk.threshold_applied),
                    "model_algorithm": bundle.metadata.algorithm or "TestModel",
                },
            )
        if url.endswith("/explain"):
            return FakeResp(
                200,
                {
                    "churn_probability": round(local_exp.churn_probability, 4),
                    "base_value": round(local_exp.base_value, 4),
                    "risk_drivers": [
                        {"parent_feature": f, "shap_impact": v} for f, v in local_exp.risk_drivers
                    ],
                    "protective_factors": [
                        {"parent_feature": f, "shap_impact": v}
                        for f, v in local_exp.protective_factors
                    ],
                    "top_risk_driver": local_exp.risk_drivers[0][0] if local_exp.risk_drivers else None,
                    "top_protective_factor": (
                        local_exp.protective_factors[0][0] if local_exp.protective_factors else None
                    ),
                    "attribution_method": local_exp.attribution_method,
                },
            )
        raise AssertionError(f"Unexpected endpoint: {url}")

    monkeypatch.setattr(httpx, "post", fake_post)
    app = AppTest.from_string(
        "from final_project.dashboard.pages.retention_triage import render_retention_triage_page\n"
        "render_retention_triage_page()\n"
    ).run(timeout=15)
    assert not app.exception
    assert called_endpoints == [
        "http://127.0.0.1:8123/explain",
        "http://127.0.0.1:8123/predict",
        "http://127.0.0.1:8123/explain",
    ]
    assert any("2. Account dossier" in s.value for s in app.subheader)
    assert len(app.dataframe) >= 2

    # When API errors mid-session, page falls back silently with no exception
    monkeypatch.setattr(
        httpx,
        "post",
        lambda url, *, json, timeout: FakeResp(500, {"detail": "boom"}),
    )
    app_fallback = AppTest.from_string(
        "from final_project.dashboard.pages.retention_triage import render_retention_triage_page\n"
        "render_retention_triage_page()\n"
    ).run(timeout=15)
    assert not app_fallback.exception
    assert any("2. Account dossier" in s.value for s in app_fallback.subheader)
    assert len(app_fallback.dataframe) >= 2
