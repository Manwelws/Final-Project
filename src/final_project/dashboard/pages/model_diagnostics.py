"""Model Benchmark & Evaluation Diagnostics."""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
import streamlit as st

from final_project.dashboard.state import (
    ModelArtifactLoadError,
    load_clean_dataset,
    load_metadata,
    load_model_bundle,
    split_model_holdout,
)
from final_project.dashboard.styles import (
    CHART_HEIGHT_COMPACT,
    CHART_HEIGHT_WIDE,
    COLORS,
    format_auc,
    format_count,
    format_currency_whole,
    format_prob,
    render_missing_model_error,
    render_page_header,
    style_plotly_figure,
)
from final_project.domain.cost import CostMatrix
from final_project.evaluation import compute_metrics_at_threshold, optimize_threshold
from final_project.models import (
    BENCHMARK_ALL_ALGORITHMS,
    CANDIDATE_ALGORITHM_SPECS,
    benchmark_candidates,
    compute_scale_pos_weight,
    get_candidate_model,
)

logger = logging.getLogger(__name__)

LIVE_CANDIDATE_ALGORITHMS: tuple[str, ...] = (
    "logistic_regression",
    "lightgbm",
    "xgboost",
    "random_forest",
)

_LIVE_ALGORITHM_DISPLAY_NAMES: dict[str, str] = {
    spec.canonical_name: spec.display_name
    for spec in CANDIDATE_ALGORITHM_SPECS
    if spec.canonical_name in LIVE_CANDIDATE_ALGORITHMS
}


def train_and_evaluate_candidate(
    algorithm: str,
    balanced: bool,
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    X_val: pd.DataFrame,
    y_val: pd.Series | np.ndarray,
    X_test: pd.DataFrame,
    y_test: pd.Series | np.ndarray,
    *,
    cost_matrix: CostMatrix | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Fit a candidate classifier strictly in-memory, calibrate cutoff on validation, and evaluate on holdout."""
    if algorithm not in LIVE_CANDIDATE_ALGORITHMS:
        allowed = ", ".join(f"'{a}'" for a in LIVE_CANDIDATE_ALGORITHMS)
        raise ValueError(f"Unsupported live candidate algorithm '{algorithm}'. Choose from {allowed}.")

    resolved_cost = cost_matrix if cost_matrix is not None else CostMatrix()
    y_train_series = y_train if isinstance(y_train, pd.Series) else pd.Series(y_train)
    y_val_arr = np.asarray(y_val, dtype=int).ravel()
    y_test_arr = np.asarray(y_test, dtype=int).ravel()

    scale_pos_weight = compute_scale_pos_weight(y_train_series)
    estimator = get_candidate_model(
        algorithm,
        balanced=balanced,
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
    )

    t0 = time.perf_counter()
    estimator.fit(X_train, y_train_series)
    train_time_s = float(time.perf_counter() - t0)

    y_val_prob = np.asarray(estimator.predict_proba(X_val))[:, 1]
    val_opt = optimize_threshold(
        y_true=y_val_arr,
        y_probs=y_val_prob,
        cost_fn=resolved_cost.cost_fn,
        cost_fp=resolved_cost.cost_fp,
    )
    optimal_cutoff = float(val_opt.cost_optimal_threshold)

    y_test_prob = np.asarray(estimator.predict_proba(X_test))[:, 1]
    holdout_roc_auc = float(roc_auc_score(y_test_arr, y_test_prob))
    pr_auc = float(average_precision_score(y_test_arr, y_test_prob))
    fpr, tpr, _ = roc_curve(y_test_arr, y_test_prob)

    default_metrics = compute_metrics_at_threshold(
        y_test_arr,
        y_test_prob,
        threshold=0.50,
        cost_fn=resolved_cost.cost_fn,
        cost_fp=resolved_cost.cost_fp,
    )
    optimal_metrics = compute_metrics_at_threshold(
        y_test_arr,
        y_test_prob,
        threshold=optimal_cutoff,
        cost_fn=resolved_cost.cost_fn,
        cost_fp=resolved_cost.cost_fp,
    )
    holdout_cost_savings = float(resolved_cost.compute_net_savings(default_metrics.cost, optimal_metrics.cost))

    display_name = _LIVE_ALGORITHM_DISPLAY_NAMES.get(algorithm, algorithm)
    imbalance_strategy = "Balanced" if balanced else "Unweighted"

    return {
        "algorithm": algorithm,
        "display_name": display_name,
        "balanced": bool(balanced),
        "imbalance_strategy": imbalance_strategy,
        "label": f"{display_name} ({imbalance_strategy})",
        "holdout_roc_auc": holdout_roc_auc,
        "pr_auc": pr_auc,
        "optimal_cutoff": optimal_cutoff,
        "holdout_cost_savings": holdout_cost_savings,
        "train_time_s": train_time_s,
        "fpr": [float(v) for v in fpr],
        "tpr": [float(v) for v in tpr],
    }


_CANDIDATE_OVERLAY_COLORS: tuple[str, ...] = (
    COLORS["success"],
    COLORS["warning"],
    COLORS["violet"],
    COLORS["danger"],
    COLORS["cyan"],
)


def generate_candidate_roc_overlay(
    champion_fpr: np.ndarray | list[float],
    champion_tpr: np.ndarray | list[float],
    champion_auc: float,
    champion_label: str,
    candidates: list[dict[str, Any]],
    *,
    height: int = CHART_HEIGHT_WIDE,
) -> go.Figure:
    """Generate light-mode overlaid ROC curves comparing the Production Champion against live candidates."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=list(champion_fpr),
            y=list(champion_tpr),
            mode="lines",
            name=f"{champion_label} (AUC = {format_auc(champion_auc)})",
            line=dict(color=COLORS["primary"], width=2.8),
            hovertemplate=f"{champion_label}<br>FPR: %{{x:.3f}}<br>TPR: %{{y:.3f}}<extra></extra>",
        )
    )

    for idx, candidate in enumerate(candidates):
        color = _CANDIDATE_OVERLAY_COLORS[idx % len(_CANDIDATE_OVERLAY_COLORS)]
        label = str(candidate.get("label") or candidate.get("display_name") or candidate.get("algorithm", "Candidate"))
        auc_val = float(candidate["holdout_roc_auc"])
        fig.add_trace(
            go.Scatter(
                x=list(candidate["fpr"]),
                y=list(candidate["tpr"]),
                mode="lines",
                name=f"{label} (AUC = {format_auc(auc_val)})",
                line=dict(color=color, width=2.2, dash="dash" if idx % 2 == 1 else "solid"),
                hovertemplate=f"{label}<br>FPR: %{{x:.3f}}<br>TPR: %{{y:.3f}}<extra></extra>",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Guess (0.500)",
            line=dict(color=COLORS["gray"], width=1.5, dash="dot"),
            hoverinfo="skip",
        )
    )

    fig.update_layout(title="Production Champion vs. Live Candidate ROC Overlay")
    style_plotly_figure(fig, height=height)
    fig.update_xaxes(title_text="False Positive Rate (FPR)")
    fig.update_yaxes(title_text="True Positive Rate (Recall)")
    return fig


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
    return pd.DataFrame(
        {
            "Model": results["model"],
            "Class Weighting": results["weighting"],
            "CV ROC-AUC": [
                f"{mean:.3f} ± {std:.3f}"
                for mean, std in zip(results["roc_auc_mean"], results["roc_auc_std"])
            ],
            "CV PR-AUC": [
                f"{mean:.3f} ± {std:.3f}"
                for mean, std in zip(results["pr_auc_mean"], results["pr_auc_std"])
            ],
        }
    )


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


def generate_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    height: int = CHART_HEIGHT_COMPACT,
) -> go.Figure:
    """Generate light-mode Plotly ROC curve with AUC metric."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc_val = float(roc_auc_score(y_true, y_prob))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=f"Production Champion (AUC = {format_auc(auc_val)})",
            line=dict(color=COLORS["primary"], width=2.5),
            fill="tozeroy",
            fillcolor="rgba(2, 132, 199, 0.10)",
            hovertemplate="FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Guess (0.500)",
            line=dict(color=COLORS["gray"], width=1.5, dash="dash"),
            hoverinfo="skip",
        )
    )

    fig.update_layout(title="Receiver Operating Characteristic (ROC)")
    style_plotly_figure(fig, height=height)
    fig.update_xaxes(title_text="False Positive Rate (FPR)")
    fig.update_yaxes(title_text="True Positive Rate (Recall)")
    return fig


def generate_pr_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    optimal_cutoff: float | None = None,
    *,
    height: int = CHART_HEIGHT_COMPACT,
) -> go.Figure:
    """Generate light-mode Precision-Recall curve highlighting Cost-Optimal Cutoff."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    pr_auc = float(average_precision_score(y_true, y_prob))
    base_rate = float(np.mean(y_true))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=recall,
            y=precision,
            mode="lines",
            name=f"PR Curve (AP = {format_auc(pr_auc)})",
            line=dict(color=COLORS["success"], width=2.5),
            fill="tozeroy",
            fillcolor="rgba(5, 150, 105, 0.10)",
            hovertemplate="Recall: %{x:.3f}<br>Precision: %{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[base_rate, base_rate],
            mode="lines",
            name=f"Base Churn Rate ({format_prob(base_rate)})",
            line=dict(color=COLORS["gray"], width=1.5, dash="dash"),
            hoverinfo="skip",
        )
    )

    if optimal_cutoff is not None and len(thresholds) > 0:
        idx = int(np.argmin(np.abs(thresholds - optimal_cutoff)))
        opt_recall = recall[idx]
        opt_prec = precision[idx]

        fig.add_trace(
            go.Scatter(
                x=[opt_recall],
                y=[opt_prec],
                mode="markers+text",
                name=f"Cost-Optimal Cutoff ({optimal_cutoff:.2f})",
                marker=dict(size=11, color=COLORS["warning"], symbol="diamond"),
                text=[f"τ = {optimal_cutoff:.2f}"],
                textposition="top right",
                hovertemplate=f"Cutoff τ = {optimal_cutoff:.2f}<br>Recall: %{{x:.3f}}<br>Precision: %{{y:.3f}}<extra></extra>",
            )
        )

    fig.update_layout(title="Precision-Recall Curve (PR)")
    style_plotly_figure(fig, height=height)
    fig.update_xaxes(title_text="Recall (Sensitivity)")
    fig.update_yaxes(title_text="Precision")
    return fig


def generate_cost_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_fn: float | None = None,
    cost_fp: float | None = None,
    optimal_cutoff: float | None = None,
    *,
    height: int = CHART_HEIGHT_COMPACT,
) -> go.Figure:
    """Generate light-mode Expected Business Loss vs. Decision Cutoff curve."""
    default_costs = CostMatrix()
    cost_fn = default_costs.cost_fn if cost_fn is None else cost_fn
    cost_fp = default_costs.cost_fp if cost_fp is None else cost_fp
    cutoffs = np.linspace(0.01, 0.99, 99)
    costs = [
        compute_metrics_at_threshold(y_true, y_prob, threshold=float(t), cost_fn=cost_fn, cost_fp=cost_fp).cost
        for t in cutoffs
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=cutoffs,
            y=costs,
            mode="lines",
            name="Expected Business Loss ($)",
            line=dict(color=COLORS["warning"], width=2.5),
            hovertemplate="Cutoff: %{x:.2f}<br>Expected Loss: $%{y:,.0f}<extra></extra>",
        )
    )

    if optimal_cutoff is not None:
        opt_m = compute_metrics_at_threshold(
            y_true, y_prob, threshold=optimal_cutoff, cost_fn=cost_fn, cost_fp=cost_fp
        )
        fig.add_trace(
            go.Scatter(
                x=[optimal_cutoff],
                y=[opt_m.cost],
                mode="markers+text",
                name=f"Cost-Optimal ({optimal_cutoff:.2f}: ${opt_m.cost:,.0f})",
                marker=dict(size=12, color=COLORS["success"], symbol="star"),
                text=[f"τ = {optimal_cutoff:.2f} (${opt_m.cost:,.0f})"],
                textposition="top right",
                hovertemplate="Cost-Optimal Cutoff τ: %{x:.2f}<br>Expected Loss: $%{y:,.0f}<extra></extra>",
            )
        )

    def_m = compute_metrics_at_threshold(y_true, y_prob, threshold=0.50, cost_fn=cost_fn, cost_fp=cost_fp)
    fig.add_trace(
        go.Scatter(
            x=[0.50],
            y=[def_m.cost],
            mode="markers+text",
            name=f"0.50 Reference (${def_m.cost:,.0f})",
            marker=dict(size=10, color=COLORS["danger"], symbol="x"),
            text=[f"0.50 (${def_m.cost:,.0f})"],
            textposition="top right",
            hovertemplate="0.50 Reference Cutoff: %{x:.2f}<br>Expected Loss: $%{y:,.0f}<extra></extra>",
        )
    )

    fig.update_layout(title="Cost-Utility Threshold Optimization Curve")
    style_plotly_figure(fig, height=height)
    fig.update_xaxes(title_text="Decision Cutoff (Probability Threshold)")
    fig.update_yaxes(title_text="Expected Loss ($ USD)")
    return fig


def generate_confusion_matrix_heatmap(
    tp: int,
    fp: int,
    tn: int,
    fn: int,
    normalize: bool = False,
    *,
    height: int = CHART_HEIGHT_COMPACT,
) -> go.Figure:
    """Generate light-mode annotated 2x2 confusion matrix heatmap."""
    total = tp + fp + tn + fn
    matrix = np.array([[tn, fp], [fn, tp]])

    if normalize and total > 0:
        display_matrix = (matrix / total) * 100
        text_matrix = [
            [f"TN: {tn:,}<br>({display_matrix[0, 0]:.1f}%)", f"FP: {fp:,}<br>({display_matrix[0, 1]:.1f}%)"],
            [f"FN: {fn:,}<br>({display_matrix[1, 0]:.1f}%)", f"TP: {tp:,}<br>({display_matrix[1, 1]:.1f}%)"],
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
            textfont=dict(size=14, color=COLORS["text_main"]),
            colorscale=[
                [0.0, "#F8FAFC"],
                [0.5, "#BAE6FD"],
                [1.0, "#0284C7"],
            ],
            showscale=False,
            hovertemplate="%{y}<br>%{x}<br>%{text}<extra></extra>",
        )
    )

    fig.update_layout(title="Holdout Confusion Matrix")
    style_plotly_figure(fig, height=height)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def generate_calibration_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
    *,
    height: int = CHART_HEIGHT_COMPACT,
) -> go.Figure:
    """Generate light-mode probability calibration reliability curve with Brier score."""
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins)
    brier = float(brier_score_loss(y_true, y_prob))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=prob_pred,
            y=prob_true,
            mode="lines+markers",
            name=f"Model Reliability (Brier = {brier:.3f})",
            line=dict(color=COLORS["violet"], width=2.5),
            marker=dict(size=8, color=COLORS["violet"]),
            hovertemplate="Predicted: %{x:.3f}<br>Observed: %{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Perfect Calibration",
            line=dict(color=COLORS["gray"], width=1.5, dash="dash"),
            hoverinfo="skip",
        )
    )

    fig.update_layout(title="Probability Calibration (Reliability Diagram)")
    style_plotly_figure(fig, height=height)
    fig.update_xaxes(title_text="Mean Predicted Churn Probability")
    fig.update_yaxes(title_text="Empirical Fraction of Churners")
    return fig


def _render_live_candidate_trainer(
    *,
    X_train_full: pd.DataFrame,
    y_train_full: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    roc_score: float,
    pr_score: float,
    optimal_cutoff: float,
    m_opt_cost: float,
    active_algo: str,
    champion_balanced: bool | None,
    cost_matrix: CostMatrix,
    random_state: int,
) -> None:
    """Render the interactive in-memory Train & Evaluate Candidate panel and comparison views."""
    st.subheader("Train & Evaluate Candidate")
    st.caption(
        "Fit a candidate architecture strictly in-memory, calibrate its Cost-Optimal Cutoff on a "
        "validation split, and compare against the Production Champion on the holdout partition "
        "without modifying production artifacts."
    )

    st.session_state.setdefault("live_candidate_runs", [])

    with st.container(border=True):
        ctrl_algo, ctrl_imb, ctrl_run, ctrl_clear = st.columns(
            [2.2, 2.0, 1.4, 1.0], vertical_alignment="bottom"
        )
        with ctrl_algo:
            selected_algo = st.selectbox(
                "Candidate algorithm",
                options=list(LIVE_CANDIDATE_ALGORITHMS),
                format_func=lambda a: _LIVE_ALGORITHM_DISPLAY_NAMES.get(a, a),
                key="live_candidate_algorithm",
                help="Fast candidate architectures supported for interactive in-memory training and holdout comparison.",
            )
        with ctrl_imb:
            imbalance_choice = st.segmented_control(
                "Imbalance Strategy",
                options=["Balanced", "Unweighted"],
                default="Balanced",
                selection_mode="single",
                key="live_candidate_imbalance_strategy",
                help=(
                    "Algorithmic class weighting (class_weight='balanced' or scale_pos_weight for XGBoost) "
                    "vs. unweighted fit, preserving binary one-hot feature integrity."
                ),
            )
        with ctrl_run:
            run_clicked = st.button(
                "Train & Evaluate",
                type="primary",
                icon=":material/play_arrow:",
                width="stretch",
                key="live_candidate_train_btn",
            )
        with ctrl_clear:
            clear_clicked = st.button(
                "Clear runs",
                icon=":material/delete_sweep:",
                width="stretch",
                key="live_candidate_clear_btn",
            )

    if clear_clicked:
        st.session_state["live_candidate_runs"] = []

    if run_clicked:
        balanced = imbalance_choice != "Unweighted"
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_train_full,
            y_train_full,
            test_size=0.125,
            stratify=y_train_full,
            random_state=random_state,
        )
        display_name = _LIVE_ALGORITHM_DISPLAY_NAMES.get(selected_algo, selected_algo)
        with st.spinner(f"Training {display_name} in memory…"):
            result = train_and_evaluate_candidate(
                selected_algo,
                balanced,
                X_tr,
                y_tr,
                X_val,
                y_val,
                X_test,
                y_test,
                cost_matrix=cost_matrix,
                random_state=random_state,
            )

        existing_runs: list[dict[str, Any]] = list(st.session_state["live_candidate_runs"])
        replaced = False
        for idx, prev in enumerate(existing_runs):
            if prev["algorithm"] == result["algorithm"] and prev["balanced"] == result["balanced"]:
                existing_runs[idx] = result
                replaced = True
                break
        if not replaced:
            existing_runs.append(result)
        st.session_state["live_candidate_runs"] = existing_runs

    candidate_runs: list[dict[str, Any]] = list(st.session_state["live_candidate_runs"])
    if not candidate_runs:
        return

    champ_default = compute_metrics_at_threshold(
        y_true,
        y_prob,
        threshold=0.50,
        cost_fn=cost_matrix.cost_fn,
        cost_fp=cost_matrix.cost_fp,
    )
    champ_savings = cost_matrix.compute_net_savings(champ_default.cost, m_opt_cost)
    champ_imbalance = (
        "Balanced"
        if champion_balanced is True
        else ("Unweighted" if champion_balanced is False else "Production")
    )

    rows = [
        {
            "Model": f"Production Champion ({active_algo})",
            "Imbalance Strategy": champ_imbalance,
            "Holdout ROC-AUC": format_auc(roc_score),
            "PR-AUC": format_auc(pr_score),
            "Optimal Cutoff τ": f"{optimal_cutoff:.2f}",
            "Holdout Cost Savings": format_currency_whole(champ_savings),
            "Train Time": "Production",
        }
    ]
    for run in candidate_runs:
        rows.append(
            {
                "Model": run["display_name"],
                "Imbalance Strategy": run["imbalance_strategy"],
                "Holdout ROC-AUC": format_auc(run["holdout_roc_auc"]),
                "PR-AUC": format_auc(run["pr_auc"]),
                "Optimal Cutoff τ": f"{run['optimal_cutoff']:.2f}",
                "Holdout Cost Savings": format_currency_whole(run["holdout_cost_savings"]),
                "Train Time": f"{run['train_time_s']:.2f}s",
            }
        )

    st.markdown("##### Production Champion vs. Candidate")
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        alt=(
            "Production Champion vs. live in-memory candidate comparison on Holdout ROC-AUC, "
            "PR-AUC, Optimal Cutoff, Holdout Cost Savings, and Train Time"
        ),
    )

    champ_fpr, champ_tpr, _ = roc_curve(y_true, y_prob)
    fig_overlay = generate_candidate_roc_overlay(
        champion_fpr=champ_fpr,
        champion_tpr=champ_tpr,
        champion_auc=roc_score,
        champion_label=f"Production Champion ({active_algo})",
        candidates=candidate_runs,
    )
    st.plotly_chart(
        fig_overlay,
        width="stretch",
        alt=(
            f"Overlaid holdout ROC curves comparing Production Champion ({active_algo}) "
            f"with {len(candidate_runs)} live candidate run(s)"
        ),
    )


def render_model_benchmark_section() -> None:
    """Render the Model Benchmark & Evaluation Diagnostics section."""
    try:
        X, y, _ = load_clean_dataset()
        bundle = load_model_bundle()
        meta = load_metadata()
    except (ModelArtifactLoadError, OSError, ValueError) as exc:
        logger.error("Failed to load dataset or model artifacts: %s", exc, exc_info=True)
        render_missing_model_error(str(exc))
        return

    if X is None or y is None or len(X) == 0 or bundle is None:
        render_missing_model_error("Evaluation dataset or model bundle is empty.")
        return

    random_state = bundle.metadata.random_state
    test_samples = bundle.metadata.test_samples
    X_train_full, X_test, y_train_full, y_test = split_model_holdout(
        X, y, test_samples=test_samples, random_state=random_state
    )
    y_prob = bundle.predict_proba(X_test)
    y_true = np.asarray(y_test)
    optimal_cutoff = float(bundle.metadata.optimal_threshold)

    roc_score = float(roc_auc_score(y_true, y_prob))
    pr_score = float(average_precision_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, y_prob))

    base_rate = float(np.mean(y_true))
    roc_delta = roc_score - 0.50
    pr_delta = pr_score - base_rate
    brier_delta = brier - base_rate * (1.0 - base_rate)
    cost_matrix = CostMatrix()
    m_opt = compute_metrics_at_threshold(
        y_true,
        y_prob,
        threshold=optimal_cutoff,
        cost_fn=cost_matrix.cost_fn,
        cost_fp=cost_matrix.cost_fp,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric(
            label="Holdout ROC-AUC",
            value=format_auc(roc_score),
            delta=f"{roc_delta:+.3f} vs random",
            border=True,
            help="Out-of-sample ranking discrimination across all possible churn probability thresholds on the holdout partition.",
        )
    with c2:
        st.metric(
            label="Holdout PR-AUC",
            value=format_auc(pr_score),
            delta=f"{pr_delta:+.3f} vs {format_prob(base_rate)} base",
            border=True,
            help="Area under the Precision-Recall curve measuring churner capture quality under class imbalance.",
        )
    with c3:
        st.metric(
            label="Brier Score",
            value=f"{brier:.3f}",
            delta=f"{brier_delta:+.3f} vs base rate",
            delta_color="inverse",
            border=True,
            help="Mean squared error of predicted churn probabilities; lower values indicate better probability calibration.",
        )
    with c4:
        st.metric(
            label="Optimal Recall",
            value=format_prob(m_opt.recall),
            delta=f"Cutoff τ = {optimal_cutoff:.2f} ({m_opt.tp}/{m_opt.tp + m_opt.fn})",
            border=True,
            help="Share of holdout churners captured at the Cost-Optimal Cutoff τ calibrated for $200 FN and $20 FP costs.",
        )

    # Candidate Benchmark Comparison Section
    st.subheader("Candidate Model Benchmark & Architecture Leaderboard")
    active_algo = bundle.metadata.algorithm
    cv_auc = meta.get("cv_auc_mean")
    cv_std = meta.get("cv_auc_std")
    if cv_auc is None:
        st.info(f"CV ROC-AUC is unavailable for the active production champion **`{active_algo}`**.")
    else:
        cv_summary = f"{format_auc(cv_auc)} ± {cv_std:.3f}" if cv_std is not None else format_auc(cv_auc)
        st.info(
            f"Active production champion **`{active_algo}`** has a recorded 5-fold CV ROC-AUC of **{cv_summary}**."
        )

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
                        get_extended_model_benchmarks
                        if bench_view == "All supported candidates"
                        else get_candidate_benchmarks
                    )
                    bench_df = benchmark(random_state=random_state, test_samples=test_samples)
                except (OSError, ImportError, ValueError) as exc:
                    logger.warning("Candidate benchmark unavailable: %s", exc, exc_info=True)
                    st.info("Candidate benchmark results are unavailable for the current dataset.")
                else:
                    st.caption(
                        f"5-fold stratified cross-validation on the training partition across "
                        f"{bench_df['Model'].nunique()} architectures using algorithmic Imbalance Strategy weighting."
                    )
                    st.dataframe(
                        bench_df,
                        hide_index=True,
                        width="stretch",
                        alt="5-fold cross-validation ROC-AUC and PR-AUC scores by candidate algorithm and class weighting",
                    )

    _render_live_candidate_trainer(
        X_train_full=X_train_full,
        y_train_full=y_train_full,
        X_test=X_test,
        y_test=y_test,
        y_true=y_true,
        y_prob=y_prob,
        roc_score=roc_score,
        pr_score=pr_score,
        optimal_cutoff=optimal_cutoff,
        m_opt_cost=m_opt.cost,
        active_algo=active_algo,
        champion_balanced=bundle.metadata.balanced,
        cost_matrix=cost_matrix,
        random_state=random_state,
    )

    # Interactive Diagnostic Curves
    st.subheader(f"Holdout Evaluation Curves (N = {format_count(len(y_test))})")

    tab_disc, tab_cost, tab_calib = st.tabs(
        ["Discrimination Curves", "Cost & Confusion Matrix", "Probability Calibration"]
    )

    with tab_disc:
        col_roc, col_pr = st.columns(2)
        with col_roc:
            fig_roc = generate_roc_curve(y_true, y_prob)
            st.plotly_chart(
                fig_roc,
                width="stretch",
                alt=f"Holdout ROC curve with ROC-AUC {format_auc(roc_score)} across {format_count(len(y_test))} accounts",
            )
        with col_pr:
            fig_pr = generate_pr_curve(y_true, y_prob, optimal_cutoff=optimal_cutoff)
            st.plotly_chart(
                fig_pr,
                width="stretch",
                alt=f"Holdout Precision-Recall curve with PR-AUC {format_auc(pr_score)} and Cost-Optimal Cutoff {optimal_cutoff:.2f}",
            )

    with tab_cost:
        col_cost, col_cm = st.columns(2)
        with col_cost:
            fig_cost = generate_cost_curve(
                y_true=y_true,
                y_prob=y_prob,
                cost_fn=cost_matrix.cost_fn,
                cost_fp=cost_matrix.cost_fp,
                optimal_cutoff=optimal_cutoff,
            )
            st.plotly_chart(
                fig_cost,
                width="stretch",
                alt=f"Expected business loss by decision cutoff highlighting Cost-Optimal Cutoff {optimal_cutoff:.2f}",
            )
        with col_cm:
            normalize_toggle = st.toggle("Show Confusion Matrix in Percentages", value=False)
            fig_cm = generate_confusion_matrix_heatmap(
                tp=m_opt.tp,
                fp=m_opt.fp,
                tn=m_opt.tn,
                fn=m_opt.fn,
                normalize=normalize_toggle,
            )
            st.plotly_chart(
                fig_cm,
                width="stretch",
                alt=f"Holdout confusion matrix at Cost-Optimal Cutoff {optimal_cutoff:.2f} with {m_opt.tp} true positives and {m_opt.fn} false negatives",
            )

    with tab_calib:
        col_calib, col_info = st.columns([3, 2])
        with col_calib:
            fig_calib = generate_calibration_curve(y_true, y_prob, n_bins=10)
            st.plotly_chart(
                fig_calib,
                width="stretch",
                alt=f"Probability calibration reliability diagram with Brier score {brier:.3f}",
            )
        with col_info:
            st.markdown("##### Calibration Insights")
            st.markdown(
                f"""
                - **Brier Score**: `{brier:.3f}` compared with `{base_rate * (1.0 - base_rate):.3f}` for a constant base-rate forecast.
                - **Reliability Diagram**: Compares mean predicted churn probability against observed churn fraction across 10 probability bins.
                """
            )


def render_model_diagnostics_page() -> None:
    """Render the standalone Model Benchmark & Diagnostics page."""
    render_page_header(
        "Model benchmark",
        "Production champion holdout discrimination, Cost-Optimal Cutoff calibration, and candidate cross-validation.",
    )
    render_model_benchmark_section()


if __name__ == "__main__":
    render_model_diagnostics_page()
