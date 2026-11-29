"""Page 5: MLflow Experiment Hub & Parameter Tuning Viewer."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from final_project.dashboard.state import load_mlflow_runs, load_metadata
from final_project.dashboard.styles import (
    apply_custom_styles,
    render_hero,
    render_metric_card,
    style_plotly_figure,
    COLORS,
)


def generate_parameter_scatter(
    df: pd.DataFrame,
    param_col: str = "params.learning_rate",
    metric_col: str = "metrics.cv_roc_auc",
) -> go.Figure:
    """Generate an interactive scatter plot of hyperparameter vs validation metric."""
    if df.empty or param_col not in df.columns or metric_col not in df.columns:
        fig = go.Figure()
        fig.update_layout(title="No trials available for selected parameter")
        style_plotly_figure(fig)
        return fig

    clean_df = df.dropna(subset=[param_col, metric_col]).copy()
    if clean_df.empty:
        # Fallback empty figure
        fig = go.Figure()
        fig.update_layout(title="No trials available for selected parameter")
        style_plotly_figure(fig)
        return fig

    if "tags.algorithm" in clean_df.columns:
        clean_df["Algorithm"] = clean_df["tags.algorithm"].fillna("UNKNOWN").astype(str).str.upper()
    elif "model_family" in clean_df.columns:
        clean_df["Algorithm"] = clean_df["model_family"].astype(str).str.upper()
    else:
        clean_df["Algorithm"] = "UNKNOWN"

    if "tags.status" in clean_df.columns:
        clean_df["Status"] = clean_df["tags.status"].fillna("COMPLETED").astype(str)
    else:
        clean_df["Status"] = "COMPLETED"

    if "run_name" not in clean_df.columns:
        clean_df["run_name"] = [f"trial_{i}" for i in range(len(clean_df))]

    hover_dict: dict[str, Any] = {
        param_col: ":.4f" if "learning_rate" in param_col else True,
        metric_col: ":.4f",
    }
    if "tags.balanced" in clean_df.columns:
        hover_dict["tags.balanced"] = True

    color_map = {
        "STACKING_ENSEMBLE": "#EC4899",
        "VOTING_ENSEMBLE": "#8B5CF6",
        "LOGISTIC_REGRESSION": "#10B981",
        "BAGGED_LOGISTIC": "#14B8A6",
        "LIGHTGBM": "#3B82F6",
        "XGBOOST": "#F59E0B",
        "RANDOM_FOREST": "#6366F1",
        "RANDOMFOREST": "#6366F1",
        "MLP": "#EF4444",
        "UNKNOWN": "#9CA3AF",
    }

    fig = px.scatter(
        clean_df,
        x=param_col,
        y=metric_col,
        color="Algorithm",
        color_discrete_map=color_map,
        symbol="Status",
        hover_name="run_name",
        hover_data=hover_dict,
        title=f"Hyperparameter Sensitivity: {param_col.replace('params.', '')} vs CV ROC-AUC",
    )

    style_plotly_figure(fig)
    fig.update_layout(
        xaxis_title=param_col.replace("params.", "").replace("_", " ").title(),
        yaxis_title="5-Fold Stratified CV ROC-AUC",
        height=380,
        margin=dict(l=40, r=40, t=60, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def generate_algorithm_comparison_box(df: pd.DataFrame) -> go.Figure:
    """Generate box plots comparing candidate model trial performance distributions."""
    metric_col = "metrics.cv_roc_auc" if "metrics.cv_roc_auc" in df.columns else ("ROC-AUC" if "ROC-AUC" in df.columns else None)
    if df.empty or metric_col is None:
        fig = go.Figure()
        fig.update_layout(title="No trials available")
        style_plotly_figure(fig)
        return fig

    clean_df = df.dropna(subset=[metric_col]).copy()
    if "tags.algorithm" in clean_df.columns:
        clean_df["Algorithm"] = clean_df["tags.algorithm"].fillna("UNKNOWN").astype(str).str.upper()
    elif "Model Family" in clean_df.columns:
        clean_df["Algorithm"] = clean_df["Model Family"].astype(str).str.upper()
    else:
        clean_df["Algorithm"] = "UNKNOWN"

    fig = px.box(
        clean_df,
        x="Algorithm",
        y=metric_col,
        color="Algorithm",
        color_discrete_map={
            "STACKING_ENSEMBLE": "#EC4899",
            "VOTING_ENSEMBLE": "#8B5CF6",
            "LOGISTIC_REGRESSION": "#10B981",
            "BAGGED_LOGISTIC": "#14B8A6",
            "LIGHTGBM": "#3B82F6",
            "XGBOOST": "#F59E0B",
            "RANDOM_FOREST": "#6366F1",
            "RANDOMFOREST": "#6366F1",
            "MLP": "#EF4444",
            "UNKNOWN": "#9CA3AF",
        },
        points="all",
        title="Candidate Algorithm Performance Distribution across Trials",
    )

    style_plotly_figure(fig)
    fig.update_layout(
        yaxis_title="CV ROC-AUC",
        xaxis_title="Candidate Architecture",
        height=380,
        showlegend=False,
        margin=dict(l=40, r=40, t=60, b=40),
    )
    return fig


def render_experiment_hub_page() -> None:
    """Render Page 5: MLflow Experiment Hub & Parameter Tuning Viewer."""
    render_hero(
        title="MLflow Experiment Hub & Tuning Exploration",
        subtitle="Bayesian hyperparameter optimization trials, candidate architectures, and parameter sensitivity surfaces.",
        badge="Model Governance",
    )

    # 1. Load MLflow Runs
    runs_df = load_mlflow_runs()
    if runs_df.empty:
        st.info("ℹ️ No MLflow runs found. Run `churn train --tune` to record Bayesian hyperparameter optimization trials to the tracking store (`sqlite:///mlflow.db`).")
        return

    # 2. Executive Metrics Summary
    auc_col = "metrics.cv_roc_auc"
    scored_runs = runs_df.dropna(subset=[auc_col]) if auc_col in runs_df else pd.DataFrame()
    if scored_runs.empty:
        st.info("No tracked trials have a CV ROC-AUC score yet.")
        return

    statuses = runs_df.get("tags.status", pd.Series(index=runs_df.index, dtype=str))
    completed_trials = int(statuses.eq("COMPLETED").fillna(False).sum())
    pruned_trials = int(statuses.eq("PRUNED").fillna(False).sum())
    best_run = scored_runs.loc[scored_runs[auc_col].idxmax()]
    best_auc = best_run[auc_col]
    algorithm_col = "tags.algorithm"
    winning_algo = best_run.get(algorithm_col)
    winning_algo = str(winning_algo).upper() if pd.notna(winning_algo) else "Unavailable"

    meta = load_metadata()
    prod_algo = meta.get("algorithm") or "Unavailable"
    prod_auc = meta.get("cv_auc_mean")
    prod_auc_label = f"{prod_auc:.4f}" if prod_auc is not None else "Unavailable"
    auc_delta = best_auc - prod_auc if prod_auc is not None else None

    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    with m_col1:
        render_metric_card(
            label="Total Tracked Trials",
            value=f"{len(runs_df)}",
            delta=f"{completed_trials} completed",
            delta_variant="positive",
            subtext=f"{pruned_trials} pruned early",
        )
    with m_col2:
        render_metric_card(
            label="Peak Tuning ROC-AUC",
            value=f"{best_auc:.4f}",
            delta=f"{auc_delta:+.4f} vs deployed" if auc_delta is not None else "Production CV unavailable",
            delta_variant="positive" if auc_delta is not None and auc_delta > 0 else "neutral",
            subtext="Cross-validation",
        )
    with m_col3:
        render_metric_card(
            label="Tuning Champion",
            value=winning_algo,
            delta="Optimal Bayes Trial",
            delta_variant="positive",
            subtext=f"Run: {best_run.get('run_name', 'N/A')[:18]}",
        )
    with m_col4:
        render_metric_card(
            label="Active Deployed Model",
            value=prod_algo.replace("Classifier", ""),
            delta=f"CV ROC-AUC: {prod_auc_label}",
            delta_variant="neutral",
            subtext="Production Baseline",
        )

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
    st.info(
        f"🏛️ **Model Governance Status:** Active production model serving live inference is **`{prod_algo}`** (CV ROC-AUC: `{prod_auc_label}`). "
        f"The hyperparameter optimization study tested candidate architectures and identified **`{winning_algo}`** as the highest-performing architecture (Peak ROC-AUC: `{best_auc:.4f}`)."
    )

    # 3. Interactive Filter Toolbar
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

    # Apply filters
    filtered_df = runs_df.copy()
    if selected_algo != "All":
        filtered_df = filtered_df[filtered_df["tags.algorithm"] == selected_algo]
    if selected_status != "All":
        filtered_df = filtered_df[filtered_df["tags.status"] == selected_status]

    # 4. Sensitivity & Distribution Charts
    c_col1, c_col2 = st.columns(2)
    with c_col1:
        st.plotly_chart(
            generate_parameter_scatter(filtered_df, param_col=param_col),
            width="stretch",
            alt="Trial ROC-AUC by the selected hyperparameter",
        )
    with c_col2:
        st.plotly_chart(
            generate_algorithm_comparison_box(runs_df),
            width="stretch",
            alt="Distribution of trial ROC-AUC by candidate algorithm",
        )

    # 5. Interactive Runs Explorer Table
    st.markdown("### 📋 Trial Optimization Log")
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

    st.dataframe(clean_table, width="stretch", height=280, alt="Hyperparameter trial status, parameters and scores")

    # 6. MLOps System & Lineage Governance
    st.markdown("### 🏛️ MLOps Governance & Reproduction Guidance")
    g_col1, g_col2 = st.columns(2)

    with g_col1:
        g1_html = (
            '<div class="glass-card">'
            '<div style="font-weight: 700; font-size: 1.0rem; color: #FFFFFF; margin-bottom: 0.4rem;">'
            '🚀 Launching Local MLflow Dashboard'
            '</div>'
            '<div style="font-size: 0.82rem; color: #D1D5DB; line-height: 1.6;">'
            'The pipeline tracks full artifacts, model binaries, and parameters in the standard SQLite tracking store:'
            '<br><br>'
            '<code style="color: #60A5FA; background: #1F2937; padding: 0.2rem 0.5rem; border-radius: 4px;">'
            'uv run mlflow ui --port 5000 --backend-store-uri sqlite:///mlflow.db'
            '</code>'
            '<br><br>'
            'Open <b>http://localhost:5000</b> to explore full run lineage, artifact downloads, and nested cross-validation runs.'
            '</div>'
            '</div>'
        )
        if hasattr(st, "html"):
            st.html(g1_html)
        else:
            st.markdown(g1_html, unsafe_allow_html=True)

    with g_col2:
        g2_html = (
            '<div class="glass-card">'
            '<div style="font-weight: 700; font-size: 1.0rem; color: #FFFFFF; margin-bottom: 0.4rem;">'
            '⚙️ Reproducing the Bayesian Optimization Study'
            '</div>'
            '<div style="font-size: 0.82rem; color: #D1D5DB; line-height: 1.6;">'
            'To initiate a fresh Optuna TPE Bayesian optimization sweep across LightGBM, XGBoost, and Random Forest:'
            '<br><br>'
            '<code style="color: #34D399; background: #1F2937; padding: 0.2rem 0.5rem; border-radius: 4px;">'
            'uv run churn train --tune --n-trials 50 --cv-folds 5'
            '</code>'
            '<br><br>'
            'The search employs <code>TPESampler(seed=42)</code> with <code>MedianPruner</code> to automatically terminate unpromising parameter configurations.'
            '</div>'
            '</div>'
        )
        if hasattr(st, "html"):
            st.html(g2_html)
        else:
            st.markdown(g2_html, unsafe_allow_html=True)




if __name__ == "__main__":
    apply_custom_styles()
    render_experiment_hub_page()
