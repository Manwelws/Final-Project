"""Page 2: Model Benchmark & Evaluation Diagnostics."""

from __future__ import annotations

import logging
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from final_project.domain.cost import CostMatrix
from final_project.models import BENCHMARK_ALL_ALGORITHMS, benchmark_candidates
from final_project.evaluation import compute_metrics_at_threshold
from final_project.dashboard.state import (
    load_clean_dataset,
    load_model_bundle,
    load_metadata,
    split_model_holdout,
)
from final_project.dashboard.styles import (
    apply_custom_styles,
    render_hero,
    render_metric_card,
    style_plotly_figure,
    COLORS,
)

logger = logging.getLogger(__name__)


@st.cache_data(show_spinner=False, max_entries=8)
def _run_candidate_benchmarks(
    X: pd.DataFrame, y: pd.Series, random_state: int, test_samples: int | None, extended: bool
) -> pd.DataFrame:
    X_train, _, y_train, _ = split_model_holdout(
        X, y, test_samples=test_samples, random_state=random_state,
    )
    results = benchmark_candidates(
        X_train,
        y_train,
        algorithms=BENCHMARK_ALL_ALGORITHMS if extended else None,
        random_state=random_state,
    )
    return pd.DataFrame({
        "Model": results["model"],
        "Class Weighting": results["weighting"],
        "CV ROC-AUC": [
            f"{mean:.4f} ± {std:.4f}"
            for mean, std in zip(results["roc_auc_mean"], results["roc_auc_std"])
        ],
        "CV PR-AUC": [
            f"{mean:.4f} ± {std:.4f}"
            for mean, std in zip(results["pr_auc_mean"], results["pr_auc_std"])
        ],
    })


def get_candidate_benchmarks(
    data_dir: str = "data/processed", *, random_state: int = 42, test_samples: int | None = None
) -> pd.DataFrame:
    """Return 5-fold cross-validation comparisons for the core tree models."""
    X, y, _ = load_clean_dataset(data_dir)
    return _run_candidate_benchmarks(X, y, random_state, test_samples, extended=False)


def get_extended_model_benchmarks(
    data_dir: str = "data/processed", *, random_state: int = 42, test_samples: int | None = None
) -> pd.DataFrame:
    """Return 5-fold cross-validation comparisons for all supported candidates."""
    X, y, _ = load_clean_dataset(data_dir)
    return _run_candidate_benchmarks(X, y, random_state, test_samples, extended=True)


def generate_roc_curve(y_true: np.ndarray, y_prob: np.ndarray) -> go.Figure:
    """Generate interactive Plotly ROC curve with AUC metric."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc_val = float(roc_auc_score(y_true, y_prob))

    fig = go.Figure()
    # ROC trace
    fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=f"Production Model (AUC = {auc_val:.4f})",
            line=dict(color=COLORS["primary"], width=2.5),
            fill="tozeroy",
            fillcolor="rgba(59, 130, 246, 0.12)",
        )
    )
    # Random guess baseline
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Guess (AUC = 0.50)",
            line=dict(color="#6B7280", width=1.5, dash="dash"),
        )
    )

    fig.update_layout(
        title="Receiver Operating Characteristic (ROC)",
        xaxis_title="False Positive Rate (FPR)",
        yaxis_title="True Positive Rate (TPR / Recall)",
        height=380,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return style_plotly_figure(fig)


def generate_pr_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    optimal_cutoff: float | None = None,
) -> go.Figure:
    """Generate interactive Plotly Precision-Recall curve highlighting optimal decision cutoff."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    pr_auc = float(average_precision_score(y_true, y_prob))
    base_rate = float(np.mean(y_true))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=recall,
            y=precision,
            mode="lines",
            name=f"PR Curve (AP = {pr_auc:.4f})",
            line=dict(color=COLORS["success"], width=2.5),
            fill="tozeroy",
            fillcolor="rgba(16, 185, 129, 0.10)",
        )
    )
    # Base rate horizontal reference
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[base_rate, base_rate],
            mode="lines",
            name=f"Base Churn Rate ({base_rate*100:.1f}%)",
            line=dict(color="#6B7280", width=1.5, dash="dash"),
        )
    )

    # Highlight optimal cutoff point
    # Find index closest to optimal_cutoff
    if optimal_cutoff is not None and len(thresholds) > 0:
        idx = int(np.argmin(np.abs(thresholds - optimal_cutoff)))
        opt_recall = recall[idx]
        opt_prec = precision[idx]

        fig.add_trace(
            go.Scatter(
                x=[opt_recall],
                y=[opt_prec],
                mode="markers+text",
                name=f"Optimal Cutoff ({optimal_cutoff:.2f})",
                marker=dict(size=12, color=COLORS["warning"], symbol="diamond"),
                text=[f"Cutoff {optimal_cutoff:.2f}"],
                textposition="top right",
            )
        )

    fig.update_layout(
        title="Precision-Recall Curve (PR)",
        xaxis_title="Recall (Sensitivity)",
        yaxis_title="Precision",
        height=380,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return style_plotly_figure(fig)


def generate_cost_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_fn: float | None = None,
    cost_fp: float | None = None,
    optimal_cutoff: float | None = None,
) -> go.Figure:
    """Generate Total Business Cost vs. Decision Cutoff curve."""
    default_costs = CostMatrix()
    cost_fn = default_costs.cost_fn if cost_fn is None else cost_fn
    cost_fp = default_costs.cost_fp if cost_fp is None else cost_fp
    cutoffs = np.linspace(0.01, 0.99, 99)
    costs = []
    for t in cutoffs:
        m = compute_metrics_at_threshold(y_true, y_prob, threshold=float(t), cost_fn=cost_fn, cost_fp=cost_fp)
        costs.append(m.cost)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=cutoffs,
            y=costs,
            mode="lines",
            name="Expected Business Loss ($)",
            line=dict(color=COLORS["warning"], width=2.5),
        )
    )

    if optimal_cutoff is not None:
        opt_m = compute_metrics_at_threshold(y_true, y_prob, threshold=optimal_cutoff, cost_fn=cost_fn, cost_fp=cost_fp)
        fig.add_trace(
            go.Scatter(
                x=[optimal_cutoff],
                y=[opt_m.cost],
                mode="markers+text",
                name=f"Optimal ({optimal_cutoff:.2f}: ${opt_m.cost:,.0f})",
                marker=dict(size=12, color=COLORS["success"], symbol="star"),
                text=[f"Calibrated Cost: ${opt_m.cost:,.0f}"],
                textposition="top right",
            )
        )

    # Mark default 0.50 cutoff
    def_m = compute_metrics_at_threshold(y_true, y_prob, threshold=0.50, cost_fn=cost_fn, cost_fp=cost_fp)
    fig.add_trace(
        go.Scatter(
            x=[0.50],
            y=[def_m.cost],
            mode="markers+text",
            name=f"Default (0.50: ${def_m.cost:,.0f})",
            marker=dict(size=10, color=COLORS["danger"], symbol="x"),
            text=[f"Default: ${def_m.cost:,.0f}"],
            textposition="top right",
        )
    )

    fig.update_layout(
        title="Cost-Utility Threshold Optimization Curve",
        xaxis_title="Decision Cutoff (Probability Threshold)",
        yaxis_title="Expected Loss ($ USD)",
        height=380,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return style_plotly_figure(fig)


def generate_confusion_matrix_heatmap(
    tp: int,
    fp: int,
    tn: int,
    fn: int,
    normalize: bool = False,
) -> go.Figure:
    """Generate annotated 2x2 confusion matrix heatmap."""
    total = tp + fp + tn + fn
    matrix = np.array([[tn, fp], [fn, tp]])

    if normalize and total > 0:
        display_matrix = (matrix / total) * 100
        text_matrix = [
            [f"TN: {tn:,}<br>({display_matrix[0,0]:.1f}%)", f"FP: {fp:,}<br>({display_matrix[0,1]:.1f}%)"],
            [f"FN: {fn:,}<br>({display_matrix[1,0]:.1f}%)", f"TP: {tp:,}<br>({display_matrix[1,1]:.1f}%)"],
        ]
        z_vals = display_matrix
    else:
        text_matrix = [
            [f"TN: {tn:,}", f"FP: {fp:,}"],
            [f"FN: {fn:,}", f"TP: {tp:,}"],
        ]
        z_vals = matrix

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=["Predicted: Retained (0)", "Predicted: Churned (1)"],
            y=["Actual: Retained (0)", "Actual: Churned (1)"],
            text=text_matrix,
            texttemplate="%{text}",
            textfont=dict(size=14, color="#FFFFFF", family="Outfit, sans-serif"),
            colorscale=[
                [0.0, "#111827"],
                [0.5, "#1E3A8A"],
                [1.0, "#3B82F6"],
            ],
            showscale=False,
        )
    )

    fig.update_layout(
        title="Holdout Confusion Matrix",
        height=380,
        yaxis=dict(autorange="reversed"),
    )
    return style_plotly_figure(fig)


def generate_calibration_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> go.Figure:
    """Generate Plotly calibration reliability curve with Brier score."""
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins)
    brier = float(brier_score_loss(y_true, y_prob))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=prob_pred,
            y=prob_true,
            mode="lines+markers",
            name=f"Model Reliability (Brier = {brier:.4f})",
            line=dict(color=COLORS["secondary"], width=2.5),
            marker=dict(size=8, color=COLORS["secondary"]),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Perfect Calibration",
            line=dict(color="#6B7280", width=1.5, dash="dash"),
        )
    )

    fig.update_layout(
        title="Probability Calibration (Reliability Diagram)",
        xaxis_title="Mean Predicted Churn Probability",
        yaxis_title="Empirical Fraction of Churners",
        height=380,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return style_plotly_figure(fig)


def render_model_diagnostics_page() -> None:
    """Render the Model Benchmark & Diagnostics page."""
    render_hero(
        title="Model Benchmark & Evaluation Diagnostics",
        subtitle="Cross-validation candidate ranking, discrimination curves, and probability calibration diagnostics.",
        badge="Model Diagnostics",
    )

    # 1. Load Data & Artifacts
    try:
        X, y, _ = load_clean_dataset()
        bundle = load_model_bundle()
        meta = load_metadata()
    except (OSError, ValueError) as exc:
        logger.error("Failed to load dataset or model artifacts: %s", exc, exc_info=True)
        st.info("ℹ️ No model artifact or cleaned dataset found in `models/` or `data/processed/`. Run `churn train` to generate evaluation artifacts.")
        return

    if X is None or y is None or len(X) == 0 or bundle is None:
        st.info("ℹ️ Model artifact or evaluation dataset is empty. Run `churn train` to produce diagnostic benchmarks.")
        return

    random_state = bundle.metadata.random_state
    test_samples = bundle.metadata.test_samples
    _, X_test, _, y_test = split_model_holdout(X, y, test_samples=test_samples, random_state=random_state)
    y_prob = bundle.predict_proba(X_test)
    y_true = np.asarray(y_test)
    optimal_cutoff = float(bundle.metadata.optimal_threshold)

    # 2. Executive Metric Cards
    roc_score = float(roc_auc_score(y_true, y_prob))
    pr_score = float(average_precision_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, y_prob))

    base_rate = float(np.mean(y_true))
    roc_delta = roc_score - 0.50
    pr_delta = pr_score - base_rate
    brier_delta = brier - base_rate * (1.0 - base_rate)
    cost_matrix = CostMatrix()
    m_opt = compute_metrics_at_threshold(
        y_true, y_prob, threshold=optimal_cutoff,
        cost_fn=cost_matrix.cost_fn, cost_fp=cost_matrix.cost_fp,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card(
            label="Holdout ROC-AUC",
            value=f"{roc_score:.4f}",
            delta=f"{roc_delta:+.3f} vs Random Ranking",
            delta_variant="positive" if roc_delta > 0 else "neutral",
            subtext="Holdout discrimination",
            icon="📈",
        )
    with c2:
        render_metric_card(
            label="Holdout PR-AUC",
            value=f"{pr_score:.4f}",
            delta=f"{pr_delta:+.3f} vs Base ({base_rate:.1%})",
            delta_variant="positive" if pr_delta > 0 else "neutral",
            subtext="Precision-Recall Area",
            icon="🎯",
        )
    with c3:
        render_metric_card(
            label="Brier Score",
            value=f"{brier:.4f}",
            delta=f"{brier_delta:+.3f} vs Base Rate Forecast",
            delta_variant="positive" if brier_delta < 0 else "neutral",
            subtext="Probability reliability",
            icon="⚖️",
        )
    with c4:
        render_metric_card(
            label="Optimal Recall",
            value=f"{m_opt.recall*100:.1f}%",
            delta=f"Cutoff: {optimal_cutoff:.2f}",
            delta_variant="positive",
            subtext=f"{m_opt.tp} of {m_opt.tp+m_opt.fn} Captured",
            icon="🛡️",
        )

    st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

    # 3. Candidate Benchmark Comparison Section
    st.markdown("#### 🏆 Candidate Model Benchmark & Architecture Leaderboard")
    active_algo = bundle.metadata.algorithm
    cv_auc = meta.get("cv_auc_mean")
    cv_std = meta.get("cv_auc_std")
    if cv_auc is None:
        st.info(f"CV ROC-AUC is unavailable for the active production model **`{active_algo}`**.")
    else:
        cv_summary = f"{cv_auc:.4f} ± {cv_std:.4f}" if cv_std is not None else f"{cv_auc:.4f}"
        st.info(f"Active production model **`{active_algo}`** has a recorded CV ROC-AUC of **{cv_summary}**.")

    leaderboard = st.expander("Candidate model leaderboard", on_change="rerun", key="candidate_leaderboard")
    if leaderboard.open:
        with leaderboard:
            bench_view = st.radio(
                "Leaderboard scope",
                ["Core tree models (RF, LightGBM, XGBoost)", "All supported candidates"],
                horizontal=True,
            )
            with st.spinner("Running candidate cross-validation…"):
                try:
                    benchmark = (
                        get_extended_model_benchmarks if bench_view == "All supported candidates"
                        else get_candidate_benchmarks
                    )
                    bench_df = benchmark(random_state=random_state, test_samples=test_samples)
                except (OSError, ImportError, ValueError) as exc:
                    logger.warning("Candidate benchmark unavailable: %s", exc, exc_info=True)
                    st.info("Candidate benchmark results are unavailable for the current dataset.")
                else:
                    st.caption(
                        f"5-fold stratified cross-validation on the training partition across "
                        f"{bench_df['Model'].nunique()} architectures."
                    )
                    st.dataframe(
                        bench_df,
                        hide_index=True,
                        width="stretch",
                        alt="Cross-validation scores by candidate and class weighting",
                    )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # 4. Interactive Diagnostic Curves
    st.markdown(f"#### 🔬 Holdout Evaluation Curves ($N={len(y_test):,}$)")

    tab1, tab2, tab3 = st.tabs(["📈 Discrimination Curves", "💵 Cost & Confusion Matrix", "⚖️ Probability Calibration"])

    with tab1:
        col_roc, col_pr = st.columns(2)
        with col_roc:
            fig_roc = generate_roc_curve(y_true, y_prob)
            st.plotly_chart(fig_roc, width="stretch", alt="Holdout true positive rate versus false positive rate")
        with col_pr:
            fig_pr = generate_pr_curve(y_true, y_prob, optimal_cutoff=optimal_cutoff)
            st.plotly_chart(fig_pr, width="stretch", alt="Holdout precision versus recall")

    with tab2:
        col_cost, col_cm = st.columns(2)
        with col_cost:
            fig_cost = generate_cost_curve(
                y_true=y_true,
                y_prob=y_prob,
                cost_fn=cost_matrix.cost_fn,
                cost_fp=cost_matrix.cost_fp,
                optimal_cutoff=optimal_cutoff,
            )
            st.plotly_chart(fig_cost, width="stretch", alt="Holdout cost by decision cutoff")
        with col_cm:
            normalize_toggle = st.toggle("Show Confusion Matrix in Percentages", value=False)
            fig_cm = generate_confusion_matrix_heatmap(
                tp=m_opt.tp,
                fp=m_opt.fp,
                tn=m_opt.tn,
                fn=m_opt.fn,
                normalize=normalize_toggle,
            )
            st.plotly_chart(fig_cm, width="stretch", alt="Observed versus predicted churn at the optimal cutoff")

    with tab3:
        col_calib, col_info = st.columns([3, 2])
        with col_calib:
            fig_calib = generate_calibration_curve(y_true, y_prob, n_bins=10)
            st.plotly_chart(fig_calib, width="stretch", alt="Predicted churn probability versus observed churn rate")
        with col_info:
            st.markdown("##### 📌 Calibration Insights")
            st.markdown(
                f"""
                - **Brier score** is `{brier:.4f}`. A constant forecast at the holdout churn rate has a Brier score of `{base_rate * (1.0 - base_rate):.4f}`.
                - **Calibration curve** compares the predicted churn probability with the observed churn rate in each bin.
                """
            )


if __name__ == "__main__":
    apply_custom_styles()
    render_model_diagnostics_page()
