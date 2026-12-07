"""MLflow Experiment Hub & Optuna Hyperparameter Tuning Viewer."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from final_project.dashboard.state import load_metadata, load_mlflow_runs
from final_project.dashboard.styles import (
    CHART_HEIGHT_COMPACT,
    COLORS,
    format_auc,
    format_count,
    render_page_header,
    style_plotly_figure,
)

_EMPTY_MLFLOW_MESSAGE = (
    "No MLflow optimization runs logged locally yet. Run `uv run churn train --tune` to record Optuna trials, "
    "or use **Model benchmark** above to inspect the production champion."
)

_ALGORITHM_COLORS: dict[str, str] = {
    "STACKING_ENSEMBLE": COLORS["danger"],
    "VOTING_ENSEMBLE": COLORS["violet"],
    "LOGISTIC_REGRESSION": COLORS["success"],
    "BAGGED_LOGISTIC": COLORS["cyan"],
    "LIGHTGBM": COLORS["primary"],
    "XGBOOST": COLORS["warning"],
    "RANDOM_FOREST": "#4F46E5",
    "RANDOMFOREST": "#4F46E5",
    "MLP": "#DC2626",
    "UNKNOWN": COLORS["gray"],
}


def _normalize_algorithm_column(df: pd.DataFrame, *, fallback_col: str) -> pd.Series:
    """Return an uppercase algorithm label Series using tags.algorithm, fallback_col, or UNKNOWN."""
    if "tags.algorithm" in df.columns:
        return df["tags.algorithm"].fillna("UNKNOWN").astype(str).str.upper()
    if fallback_col in df.columns:
        return df[fallback_col].fillna("UNKNOWN").astype(str).str.upper()
    return pd.Series("UNKNOWN", index=df.index, dtype="object")


def generate_parameter_scatter(
    df: pd.DataFrame,
    param_col: str = "params.learning_rate",
    metric_col: str = "metrics.cv_roc_auc",
) -> go.Figure:
    """Generate a light-mode scatter plot of hyperparameter value vs CV ROC-AUC."""
    if df.empty or param_col not in df.columns or metric_col not in df.columns:
        fig = go.Figure()
        fig.update_layout(title="No trials available for selected parameter")
        return style_plotly_figure(fig, height=CHART_HEIGHT_COMPACT)

    clean_df = df.dropna(subset=[param_col, metric_col]).copy()
    if clean_df.empty:
        fig = go.Figure()
        fig.update_layout(title="No trials available for selected parameter")
        return style_plotly_figure(fig, height=CHART_HEIGHT_COMPACT)

    clean_df["Algorithm"] = _normalize_algorithm_column(clean_df, fallback_col="model_family")

    if "tags.status" in clean_df.columns:
        clean_df["Status"] = clean_df["tags.status"].fillna("COMPLETED").astype(str)
    else:
        clean_df["Status"] = "COMPLETED"

    if "run_name" not in clean_df.columns:
        clean_df["run_name"] = [f"trial_{i}" for i in range(len(clean_df))]

    hover_dict: dict[str, Any] = {
        param_col: ":.4f" if "learning_rate" in param_col else True,
        metric_col: ":.3f",
    }
    if "tags.balanced" in clean_df.columns:
        hover_dict["tags.balanced"] = True

    fig = px.scatter(
        clean_df,
        x=param_col,
        y=metric_col,
        color="Algorithm",
        color_discrete_map=_ALGORITHM_COLORS,
        symbol="Status",
        hover_name="run_name",
        hover_data=hover_dict,
        title=f"Hyperparameter Sensitivity: {param_col.replace('params.', '')} vs CV ROC-AUC",
    )

    style_plotly_figure(fig, height=CHART_HEIGHT_COMPACT)
    fig.update_xaxes(title_text=param_col.replace("params.", "").replace("_", " ").title())
    fig.update_yaxes(title_text="5-Fold Stratified CV ROC-AUC")
    return fig


def generate_algorithm_comparison_box(df: pd.DataFrame) -> go.Figure:
    """Generate light-mode box plots comparing candidate algorithm trial ROC-AUC distributions."""
    metric_col = (
        "metrics.cv_roc_auc"
        if "metrics.cv_roc_auc" in df.columns
        else ("ROC-AUC" if "ROC-AUC" in df.columns else None)
    )
    if df.empty or metric_col is None:
        fig = go.Figure()
        fig.update_layout(title="No trials available")
        return style_plotly_figure(fig, height=CHART_HEIGHT_COMPACT)

    clean_df = df.dropna(subset=[metric_col]).copy()
    clean_df["Algorithm"] = _normalize_algorithm_column(clean_df, fallback_col="Model Family")

    fig = px.box(
        clean_df,
        x="Algorithm",
        y=metric_col,
        color="Algorithm",
        color_discrete_map=_ALGORITHM_COLORS,
        points="all",
        title="Candidate Algorithm Performance Distribution across Trials",
    )
    fig.update_traces(
        hovertemplate="Architecture: %{x}<br>CV ROC-AUC: %{y:.3f}<extra></extra>"
    )

    style_plotly_figure(fig, height=CHART_HEIGHT_COMPACT)
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title_text="Candidate Architecture")
    fig.update_yaxes(title_text="CV ROC-AUC")
    return fig


def render_mlflow_experiments_section() -> None:
    """Render the MLflow Experiment Hub section (composable inside Model & drift ops)."""
    runs_df = load_mlflow_runs()
    if runs_df.empty:
        st.info(_EMPTY_MLFLOW_MESSAGE)
        return

    auc_col = "metrics.cv_roc_auc"
    scored_runs = runs_df.dropna(subset=[auc_col]) if auc_col in runs_df else pd.DataFrame()
    if scored_runs.empty:
        st.info("No tracked trials have a CV ROC-AUC score yet.")
        return

    statuses = runs_df.get("tags.status", pd.Series(index=runs_df.index, dtype=str))
    completed_trials = int(statuses.eq("COMPLETED").fillna(False).sum())
    pruned_trials = int(statuses.eq("PRUNED").fillna(False).sum())
    best_run = scored_runs.loc[scored_runs[auc_col].idxmax()]
    best_auc = float(best_run[auc_col])
    algorithm_col = "tags.algorithm"
    winning_algo = best_run.get(algorithm_col)
    winning_algo = str(winning_algo).upper() if pd.notna(winning_algo) else "Unavailable"

    meta = load_metadata()
    prod_algo = meta.get("algorithm") or "Unavailable"
    prod_auc = meta.get("cv_auc_mean")
    prod_auc_label = format_auc(prod_auc) if prod_auc is not None else "Unavailable"
    auc_delta = best_auc - float(prod_auc) if prod_auc is not None else None

    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    with m_col1:
        st.metric(
            label="Total Tracked Trials",
            value=format_count(len(runs_df)),
            delta=f"{completed_trials} completed · {pruned_trials} pruned",
            delta_color="off",
            border=True,
            help="Total Optuna hyperparameter Trials logged to the MLflow Experiment tracking store.",
        )
    with m_col2:
        st.metric(
            label="Peak Tuning ROC-AUC",
            value=format_auc(best_auc),
            delta=f"{auc_delta:+.3f} vs deployed" if auc_delta is not None else "Production CV unavailable",
            delta_color="normal" if auc_delta is not None else "off",
            border=True,
            help="Highest 5-fold stratified cross-validation ROC-AUC observed across all Optuna Trials.",
        )
    with m_col3:
        st.metric(
            label="Tuning Champion",
            value=winning_algo,
            delta=f"Run: {str(best_run.get('run_name', 'N/A'))[:20]}",
            delta_color="off",
            border=True,
            help="Candidate architecture achieving the highest cross-validation ROC-AUC in the Experiment.",
        )
    with m_col4:
        st.metric(
            label="Active Deployed Model",
            value=str(prod_algo).replace("Classifier", ""),
            delta=f"CV ROC-AUC: {prod_auc_label}",
            delta_color="off",
            border=True,
            help="Production model artifact currently serving live churn predictions from models/model.joblib.",
        )

    st.info(
        f"**Model Governance Status:** Active production model serving live inference is **`{prod_algo}`** "
        f"(CV ROC-AUC: `{prod_auc_label}`). The optimization Experiment identified **`{winning_algo}`** "
        f"as the top-scoring tuning candidate (Peak CV ROC-AUC: `{format_auc(best_auc)}`)."
    )

    # Interactive Filter Toolbar
    f_col1, f_col2, f_col3 = st.columns([1, 1, 1.2])
    with f_col1:
        algorithms = runs_df.get(algorithm_col, pd.Series(dtype=str))
        algo_options = ["All"] + sorted(algorithms.dropna().unique())
        selected_algo = st.selectbox("Filter Algorithm", algo_options, index=0)
    with f_col2:
        status_options = ["All"] + sorted(statuses.dropna().unique())
        selected_status = st.selectbox("Filter Status", status_options, index=0)
    with f_col3:
        param_candidates = [
            c for c in runs_df.columns if c.startswith("params.") and runs_df[c].notna().any()
        ]
        param_col = st.selectbox(
            "Scatter X-Axis Hyperparameter",
            param_candidates if param_candidates else ["params.n_estimators"],
            index=0,
        )

    filtered_df = runs_df.copy()
    if selected_algo != "All":
        filtered_df = filtered_df[filtered_df["tags.algorithm"] == selected_algo]
    if selected_status != "All":
        filtered_df = filtered_df[filtered_df["tags.status"] == selected_status]

    # Sensitivity & Distribution Charts (340px side-by-side)
    c_col1, c_col2 = st.columns(2)
    with c_col1:
        st.plotly_chart(
            generate_parameter_scatter(filtered_df, param_col=param_col),
            width="stretch",
            alt=f"Optuna trial CV ROC-AUC plotted against {param_col.replace('params.', '')}",
        )
    with c_col2:
        st.plotly_chart(
            generate_algorithm_comparison_box(runs_df),
            width="stretch",
            alt="Distribution of 5-fold CV ROC-AUC scores across candidate model algorithms",
        )

    # Interactive Runs Explorer Table
    st.subheader("Trial Optimization Log")
    display_cols = [
        c
        for c in [
            "run_name",
            "tags.algorithm",
            "tags.status",
            "metrics.cv_roc_auc",
            "metrics.cv_roc_auc_std",
            "metrics.cv_pr_auc",
            "params.learning_rate",
            "params.n_estimators",
            "params.max_depth",
            "params.num_leaves",
            "tags.balanced",
            "start_time",
        ]
        if c in filtered_df.columns
    ]

    clean_table = filtered_df[display_cols].copy().sort_values(
        by="metrics.cv_roc_auc", ascending=False
    )
    clean_table.columns = [
        c.replace("tags.", "")
        .replace("metrics.", "")
        .replace("params.", "")
        .replace("_", " ")
        .title()
        for c in clean_table.columns
    ]

    trial_column_config = {
        col: st.column_config.NumberColumn(col, format="%.3f")
        for col in ("Cv Roc Auc", "Cv Roc Auc Std", "Cv Pr Auc")
        if col in clean_table.columns
    }

    st.dataframe(
        clean_table,
        hide_index=True,
        width="stretch",
        height=280,
        column_config=trial_column_config,
        alt="Tracked Optuna trials with algorithm, status, hyperparameters, and cross-validation scores",
    )

    # MLOps Governance Cards (native bordered containers)
    st.subheader("MLOps Governance & Reproduction")
    g_col1, g_col2 = st.columns(2)
    with g_col1:
        with st.container(border=True):
            st.markdown("**Launching Local MLflow UI**")
            st.caption(
                "Inspect full run lineage, model artifacts, and nested cross-validation parameters in SQLite:"
            )
            st.code(
                "uv run mlflow ui --port 5000 --backend-store-uri sqlite:///mlflow.db",
                language="bash",
            )
    with g_col2:
        with st.container(border=True):
            st.markdown("**Reproducing the Optuna Tuning Study**")
            st.caption(
                "Run a fresh TPE Bayesian optimization sweep with MedianPruner across candidate architectures:"
            )
            st.code(
                "uv run churn train --tune --n-trials 50 --cv-folds 5",
                language="bash",
            )


def render_experiment_hub_page() -> None:
    """Render the standalone MLflow Experiment Hub page."""
    render_page_header(
        "MLflow experiments",
        "Optuna hyperparameter Trials, candidate architecture distributions, and Experiment governance.",
    )
    render_mlflow_experiments_section()


if __name__ == "__main__":
    render_experiment_hub_page()
