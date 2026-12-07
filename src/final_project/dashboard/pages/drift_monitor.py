"""Drift & Retraining Operations (ADR 0001 Dual Monitoring & Retraining Architecture)."""

from __future__ import annotations

from collections.abc import MutableMapping
from datetime import date, timedelta
import re
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from final_project.dashboard.state import (
    load_drift_metrics,
    load_feature_psi_matrix,
    load_retraining_logs,
)
from final_project.dashboard.styles import (
    CHART_HEIGHT_COMPACT,
    CHART_HEIGHT_WIDE,
    COLORS,
    STATUS_BADGE_COLORS,
    format_auc,
    format_count,
    format_psi,
    render_page_header,
    style_plotly_figure,
)
from final_project.domain.policies import DriftPolicy
from final_project.simulation import SimulationConfig, SimulationRunResults, run_simulation

_SIMULATION_START_DATE = date(2026, 1, 5)
_WEEK_NUM_PATTERN = re.compile(r"(\d+)")

SIM_DECAY_RATE_KEY = "sim_sample_decay_rate"
SIM_AUC_TOLERANCE_KEY = "sim_auc_drop_threshold"
SIM_DRIFT_ONSET_KEY = "sim_drift_start_week"
_IN_MEMORY_RESULT_KEY = "in_memory_drift_result"
_IN_MEMORY_CONFIG_KEY = "in_memory_drift_config"


def run_in_memory_simulation(
    *,
    sample_decay_rate: float = 0.85,
    auc_drop_threshold: float = 0.05,
    drift_start_week: int = 5,
) -> tuple[SimulationRunResults, SimulationConfig]:
    """Execute the 8-week drift simulation strictly in memory without mutating disk artifacts."""
    config = SimulationConfig(
        sample_decay_rate=float(sample_decay_rate),
        auc_drop_threshold=float(auc_drop_threshold),
        drift_start_week=int(drift_start_week),
    )
    result = run_simulation(config=config, save_artifacts=False, verbose=False)
    return result, config


def clear_in_memory_simulation(session_state: MutableMapping[str, Any] | None = None) -> None:
    """Clear the in-memory simulation override and restore default SimulationConfig knob values."""
    state = st.session_state if session_state is None else session_state
    defaults = SimulationConfig()
    state.pop(_IN_MEMORY_RESULT_KEY, None)
    state.pop(_IN_MEMORY_CONFIG_KEY, None)
    state[SIM_DECAY_RATE_KEY] = float(defaults.sample_decay_rate)
    state[SIM_AUC_TOLERANCE_KEY] = float(defaults.auc_drop_threshold)
    state[SIM_DRIFT_ONSET_KEY] = int(defaults.drift_start_week)

RETRAINING_EVENTS_COLUMNS: list[str] = [
    "Triggered Week",
    "Trigger Reason",
    "Pre-Retrain Live AUC",
    "Post-Retrain Live AUC",
    "Labeled Samples",
]


def format_week_label(week: int) -> str:
    """Format a 1-indexed simulation week as a calendar label (e.g., 'Week 1 · Jan 5')."""
    week_num = int(week)
    week_date = _SIMULATION_START_DATE + timedelta(days=7 * (week_num - 1))
    return f"Week {week_num} · {week_date.strftime('%b')} {week_date.day}"


def slice_drift_to_week(drift_df: pd.DataFrame, max_week: int) -> pd.DataFrame:
    """Return a copy of drift metrics filtered to rows known as of ``max_week``."""
    if drift_df.empty or "week" not in drift_df.columns:
        return drift_df.copy()
    return drift_df.loc[drift_df["week"] <= int(max_week)].copy()


def slice_psi_matrix_to_week(psi_matrix: pd.DataFrame, max_week: int) -> pd.DataFrame:
    """Return a copy of the feature-by-week PSI matrix filtered to columns <= ``max_week``."""
    if psi_matrix.empty:
        return psi_matrix.copy()
    keep_cols: list[Any] = []
    for col in psi_matrix.columns:
        match = _WEEK_NUM_PATTERN.search(str(col))
        if match and int(match.group(1)) <= int(max_week):
            keep_cols.append(col)
    return psi_matrix[keep_cols].copy()


def build_retraining_events_table(
    drift_df: pd.DataFrame,
    retraining_logs: dict[int, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Build a Retraining Events Comparison table using only information present in ``drift_df``."""
    if drift_df.empty or "retrained" not in drift_df.columns or "week" not in drift_df.columns:
        return pd.DataFrame(columns=RETRAINING_EVENTS_COLUMNS)

    logs = retraining_logs or {}
    ordered = drift_df.sort_values("week").reset_index(drop=True)
    auc_by_week: dict[int, float] = {}
    if "retrain_model_auc_recent" in ordered.columns:
        for _, row in ordered.iterrows():
            val = row["retrain_model_auc_recent"]
            if pd.notna(val):
                auc_by_week[int(row["week"])] = float(val)

    records: list[dict[str, str]] = []
    for _, row in ordered.loc[ordered["retrained"].eq(True)].iterrows():
        week_num = int(row["week"])
        log_entry = logs.get(week_num, {})

        raw_reason = row.get("trigger_reason")
        if pd.isna(raw_reason) or not str(raw_reason).strip():
            raw_reason = log_entry.get("trigger", "Performance Decay Trigger")
        reason = str(raw_reason)

        pre_auc = row.get("retrain_model_auc_recent")
        pre_auc_label = format_auc(float(pre_auc)) if pd.notna(pre_auc) else "Pending"

        next_week = week_num + 1
        post_auc = auc_by_week.get(next_week)
        post_auc_label = (
            format_auc(post_auc)
            if post_auc is not None
            else f"Pending Week {next_week}"
        )

        n_labeled = row.get("n_labeled")
        if pd.isna(n_labeled):
            n_labeled = log_entry.get("n_labeled")
        labeled_label = format_count(int(n_labeled)) if n_labeled is not None and pd.notna(n_labeled) else "Unavailable"

        records.append(
            {
                "Triggered Week": format_week_label(week_num),
                "Trigger Reason": reason,
                "Pre-Retrain Live AUC": pre_auc_label,
                "Post-Retrain Live AUC": post_auc_label,
                "Labeled Samples": labeled_label,
            }
        )

    return pd.DataFrame(records, columns=RETRAINING_EVENTS_COLUMNS)


def _resolve_baseline_auc_col(drift_df: pd.DataFrame) -> str | None:
    """Return the preferred non-empty never-retrain baseline AUC column, or None."""
    for col in ("never_retrain_auc_live", "never_retrain_auc_reference"):
        if col in drift_df.columns and drift_df[col].notna().any():
            return col
    return None


def _resolve_status_badge(sliced_drift: pd.DataFrame) -> tuple[str, str]:
    """Return (label, color) for the monitoring status badge as of the sliced week."""
    if not sliced_drift.empty and "retrained" in sliced_drift.columns and sliced_drift["retrained"].eq(True).any():
        return "Retrained", STATUS_BADGE_COLORS["Retrained"]
    if not sliced_drift.empty:
        alert_threshold = DriftPolicy().psi_threshold_alert
        has_psi_alert = (
            ("psi_max" in sliced_drift.columns and (sliced_drift["psi_max"] >= alert_threshold).any())
            or (
                "psi_status" in sliced_drift.columns
                and sliced_drift["psi_status"].eq("Significant Shift (Drift Detected)").any()
            )
        )
        if has_psi_alert:
            return "PSI Alert", STATUS_BADGE_COLORS["PSI Alert"]
    return "Stable", STATUS_BADGE_COLORS["Stable"]


def generate_drift_timeline_chart(
    drift_df: pd.DataFrame,
    *,
    drift_start_week: int | None = None,
) -> go.Figure:
    """Generate light-mode dual-axis timeline of Live AUC and Population Stability Index (PSI)."""
    fig = make_subplots(
        rows=1,
        cols=1,
        specs=[[{"secondary_y": True}]],
    )

    if drift_df.empty:
        return style_plotly_figure(fig, height=CHART_HEIGHT_WIDE)

    onset_week = SimulationConfig().drift_start_week if drift_start_week is None else int(drift_start_week)
    ordered = drift_df.sort_values("week")
    weeks = ordered["week"].astype(int).tolist()
    live_auc = ordered["retrain_model_auc_recent"].tolist()
    baseline_col = _resolve_baseline_auc_col(ordered)
    psi_mean = ordered["psi_mean"].tolist()
    retrained = ordered["retrained"].tolist()

    # 1. Adaptive Retraining Live AUC trace
    fig.add_trace(
        go.Scatter(
            x=weeks,
            y=live_auc,
            mode="lines+markers",
            name="Adaptive Retraining Live AUC",
            line=dict(color=COLORS["success"], width=3),
            marker=dict(size=8, color=COLORS["success"]),
            hovertemplate="Week %{x}<br>Retrained Live AUC: %{y:.3f}<extra></extra>",
        ),
        secondary_y=False,
    )

    # 2. Historical Peak Live AUC Benchmark
    if "best_retrain_auc" in ordered.columns and ordered["best_retrain_auc"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=weeks,
                y=ordered["best_retrain_auc"].tolist(),
                mode="lines",
                name="Peak Live AUC Benchmark",
                line=dict(color=COLORS["warning"], width=2, dash="dot"),
                hovertemplate="Week %{x}<br>Peak Live AUC: %{y:.3f}<extra></extra>",
            ),
            secondary_y=False,
        )

    # 3. Never-Retrain Baseline AUC trace (live preferred, static reference fallback)
    if baseline_col is not None:
        baseline_trace_name = (
            "Never-Retrain Baseline (Live AUC)"
            if baseline_col == "never_retrain_auc_live"
            else "Never-Retrain Baseline (Static Ref)"
        )
        fig.add_trace(
            go.Scatter(
                x=weeks,
                y=ordered[baseline_col].tolist(),
                mode="lines+markers",
                name=baseline_trace_name,
                line=dict(color=COLORS["primary"], width=2, dash="dash"),
                marker=dict(size=6, color=COLORS["primary"]),
                hovertemplate=f"Week %{{x}}<br>{baseline_trace_name}: %{{y:.3f}}<extra></extra>",
            ),
            secondary_y=False,
        )

    # 4. Unsupervised Mean PSI on secondary axis
    fig.add_trace(
        go.Scatter(
            x=weeks,
            y=psi_mean,
            mode="lines+markers",
            name="Mean PSI (Unsupervised)",
            line=dict(color=COLORS["violet"], width=2, dash="dot"),
            marker=dict(size=6, color=COLORS["violet"]),
            hovertemplate="Week %{x}<br>Mean PSI: %{y:.2f}<extra></extra>",
        ),
        secondary_y=True,
    )

    # 5. Highlight Retraining Trigger Events
    retrain_points = [
        (w, float(auc))
        for w, r, auc in zip(weeks, retrained, live_auc)
        if bool(r) and pd.notna(auc)
    ]
    if retrain_points:
        fig.add_trace(
            go.Scatter(
                x=[pt[0] for pt in retrain_points],
                y=[pt[1] for pt in retrain_points],
                mode="markers",
                name="Performance Decay Trigger",
                marker=dict(
                    size=13,
                    color=COLORS["danger"],
                    symbol="triangle-up",
                    line=dict(width=1.5, color=COLORS["bg"]),
                ),
                hovertemplate="Week %{x}<br>Retraining Triggered (Live AUC %{y:.3f})<extra></extra>",
            ),
            secondary_y=False,
        )

    # Vertical drift onset line shown ONLY when max_week >= drift_start_week
    if max(weeks) >= onset_week:
        fig.add_vline(
            x=onset_week,
            line_width=1.5,
            line_dash="dash",
            line_color=COLORS["danger"],
            annotation_text="Covariate & Concept Drift Onset",
            annotation_position="top left",
            annotation_font=dict(color=COLORS["danger"], size=11),
        )

    fig.update_layout(title="Streaming Retraining Timeline (Live AUC & Mean PSI)")
    style_plotly_figure(fig, height=CHART_HEIGHT_WIDE)
    fig.update_xaxes(title_text="Simulation Week", dtick=1)
    fig.update_yaxes(title_text="Live AUC", secondary_y=False, range=[0.72, 0.96])
    fig.update_yaxes(
        title_text="Mean PSI",
        secondary_y=True,
        range=[0.0, 0.35],
        showgrid=False,
    )
    return fig


def generate_psi_heatmap(psi_matrix: pd.DataFrame) -> go.Figure:
    """Generate light-mode feature-by-week Population Stability Index (PSI) heatmap."""
    if psi_matrix.empty:
        return style_plotly_figure(go.Figure(), height=CHART_HEIGHT_WIDE)

    max_psi = psi_matrix.max(axis=1)
    sorted_features = max_psi.sort_values(ascending=True).index.tolist()
    sorted_df = psi_matrix.loc[sorted_features]

    z_vals = sorted_df.values
    x_labels = sorted_df.columns.tolist()
    y_labels = sorted_df.index.tolist()
    text_vals = [
        [f"{float(v):.2f}" if pd.notna(v) else "" for v in row]
        for row in z_vals
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=x_labels,
            y=y_labels,
            text=text_vals,
            texttemplate="%{text}",
            textfont=dict(size=10, color=COLORS["text_main"]),
            colorscale=[
                [0.0, "#F8FAFC"],
                [0.10, "#D1FAE5"],
                [0.25, "#FEF3C7"],
                [1.0, "#FDA4AF"],
            ],
            zmin=0.0,
            zmax=1.0,
            hovertemplate="Feature: %{y}<br>%{x}<br>PSI: %{z:.2f}<extra></extra>",
            colorbar=dict(
                title="PSI",
                tickvals=[0.0, 0.10, 0.25, 1.0],
                ticktext=["0.00", "0.10 (Stable)", "0.25 (Alert)", ">=1.00"],
            ),
        )
    )

    fig.update_layout(title="Feature-by-Week Population Stability Index (PSI) Heatmap")
    style_plotly_figure(fig, height=max(420, min(640, 22 * len(y_labels) + 120)))
    fig.update_layout(margin=dict(l=180, r=40, t=56, b=40))
    fig.update_xaxes(side="bottom", showgrid=False)
    fig.update_yaxes(showgrid=False)
    return fig


def generate_sample_decay_curve(decay_rate: float = 0.85, n_weeks: int = 8) -> go.Figure:
    """Generate light-mode Exponential Sample Decay weighting curve (w = decay_rate^age)."""
    ages = np.arange(0, n_weeks + 1)
    weights = decay_rate**ages

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=ages,
            y=weights,
            mode="lines+markers",
            name=f"Sample Weight (rate = {decay_rate:.2f})",
            line=dict(color=COLORS["primary"], width=2.5),
            marker=dict(size=8, color=COLORS["primary"]),
            fill="tozeroy",
            fillcolor="rgba(2, 132, 199, 0.12)",
            hovertemplate="Age: %{x} weeks<br>Weight: %{y:.2f}<extra></extra>",
        )
    )

    fig.update_layout(title="Exponential Sample Decay Weighting (ADR 0001)")
    style_plotly_figure(fig, height=CHART_HEIGHT_COMPACT)
    fig.update_xaxes(title_text="Sample Age in Weeks (Current Week = 0)", dtick=1)
    fig.update_yaxes(title_text="Retraining Sample Weight (w)", range=[0.0, 1.08])
    return fig


def _extract_in_memory_frames(
    in_memory: SimulationRunResults,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, dict[str, Any]]]:
    """Return defensive copies of drift metrics, PSI matrix, and empty retraining logs."""
    drift_df = in_memory.drift_metrics.copy()
    psi_matrix = (
        in_memory.psi_matrix.copy()
        if in_memory.psi_matrix is not None
        else pd.DataFrame()
    )
    return drift_df, psi_matrix, {}


def render_drift_section() -> None:
    """Render the Drift & Retraining Operations section (composable inside Model & drift ops)."""
    default_config = SimulationConfig()
    in_memory = st.session_state.get(_IN_MEMORY_RESULT_KEY)
    active_config: SimulationConfig = st.session_state.get(_IN_MEMORY_CONFIG_KEY) or default_config
    using_in_memory = in_memory is not None

    if in_memory is not None:
        drift_df, psi_matrix, retraining_logs = _extract_in_memory_frames(in_memory)
    else:
        drift_df = load_drift_metrics()
        psi_matrix = load_feature_psi_matrix()
        retraining_logs = load_retraining_logs()
        if drift_df.empty:
            st.info(
                "No drift simulation artifacts found in `data/drift/drift_metrics.csv`. "
                "Run `uv run churn simulate` from the project root, or launch an ephemeral in-memory simulation below."
            )
            if st.button("Run 8-week simulation now", type="primary", key="run_in_memory_sim"):
                with st.spinner("Running 8-week streaming drift simulation in memory…"):
                    in_memory, active_config = run_in_memory_simulation()
                    st.session_state[_IN_MEMORY_RESULT_KEY] = in_memory
                    st.session_state[_IN_MEMORY_CONFIG_KEY] = active_config
            if in_memory is None:
                return
            drift_df, psi_matrix, retraining_logs = _extract_in_memory_frames(in_memory)
            using_in_memory = True

    available_weeks = sorted(int(w) for w in drift_df["week"].dropna().unique())
    if not available_weeks:
        st.info("Drift metrics file contains no weekly records. Run `uv run churn simulate` to regenerate.")
        return

    # Prominent Timeline Scrubber, Simulation Settings Popover & Status Badge
    with st.container(border=True):
        scrub_col, settings_col, badge_col = st.columns([3.5, 1.3, 1.0], vertical_alignment="center")
        with scrub_col:
            selected_week = st.select_slider(
                "Timeline Scrubber — inspect monitoring state as of",
                options=available_weeks,
                value=available_weeks[-1],
                format_func=format_week_label,
                key="drift_timeline_week",
                help="Slices all KPIs, charts, and retraining logs to show only information known by the selected week.",
            )
        with settings_col:
            with st.popover("Simulation settings", icon=":material/tune:", width="stretch"):
                st.caption(
                    "Re-run the 8-week simulation strictly in memory without writing to committed disk artifacts."
                )
                decay_kwargs: dict[str, Any] = (
                    {}
                    if SIM_DECAY_RATE_KEY in st.session_state
                    else {"value": float(active_config.sample_decay_rate)}
                )
                tol_kwargs: dict[str, Any] = (
                    {}
                    if SIM_AUC_TOLERANCE_KEY in st.session_state
                    else {"value": float(active_config.auc_drop_threshold)}
                )
                onset_kwargs: dict[str, Any] = (
                    {}
                    if SIM_DRIFT_ONSET_KEY in st.session_state
                    else {"value": int(active_config.drift_start_week)}
                )
                sim_decay_rate = st.slider(
                    "Exponential Sample Decay rate",
                    min_value=0.50,
                    max_value=1.00,
                    step=0.05,
                    key=SIM_DECAY_RATE_KEY,
                    help="Weekly discount factor applied to older labeled samples during retraining so post-drift observations steer updates.",
                    **decay_kwargs,
                )
                sim_auc_tolerance = st.slider(
                    "Performance Decay Trigger tolerance",
                    min_value=0.02,
                    max_value=0.10,
                    step=0.01,
                    key=SIM_AUC_TOLERANCE_KEY,
                    help="Minimum drop below historical peak Live AUC required to fire supervised retraining.",
                    **tol_kwargs,
                )
                sim_drift_onset = st.slider(
                    "Drift onset week",
                    min_value=3,
                    max_value=6,
                    step=1,
                    key=SIM_DRIFT_ONSET_KEY,
                    help="Simulation week when Covariate Drift and Concept Drift begin affecting incoming customer batches.",
                    **onset_kwargs,
                )
                btn_run_col, btn_reset_col = st.columns(2)
                with btn_run_col:
                    rerun_clicked = st.button(
                        "Re-run simulation",
                        type="primary",
                        width="stretch",
                        key="rerun_in_memory_sim",
                    )
                with btn_reset_col:
                    st.button(
                        "Reset to default",
                        type="secondary",
                        width="stretch",
                        key="reset_in_memory_sim",
                        on_click=clear_in_memory_simulation,
                    )
                if rerun_clicked:
                    with st.spinner("Running custom 8-week simulation in memory…"):
                        new_result, new_config = run_in_memory_simulation(
                            sample_decay_rate=sim_decay_rate,
                            auc_drop_threshold=sim_auc_tolerance,
                            drift_start_week=sim_drift_onset,
                        )
                        st.session_state[_IN_MEMORY_RESULT_KEY] = new_result
                        st.session_state[_IN_MEMORY_CONFIG_KEY] = new_config
                    st.rerun()
        sliced_drift = slice_drift_to_week(drift_df, selected_week)
        sliced_psi = slice_psi_matrix_to_week(psi_matrix, selected_week)
        badge_label, badge_color = _resolve_status_badge(sliced_drift)
        with badge_col:
            st.badge(badge_label, color=badge_color)
            if using_in_memory:
                st.caption(
                    f"In-memory run · W{active_config.drift_start_week} · "
                    f"tol {active_config.auc_drop_threshold:.2f} · "
                    f"decay {active_config.sample_decay_rate:.2f}"
                )

    # Compute week-sliced KPI metrics
    retrain_weeks = (
        sliced_drift.loc[sliced_drift["retrained"].eq(True), "week"].astype(int).tolist()
        if "retrained" in sliced_drift.columns
        else []
    )
    retrain_count = len(retrain_weeks)

    feature_psi = sliced_psi.stack().dropna() if not sliced_psi.empty else pd.Series(dtype=float)
    if feature_psi.empty:
        peak_psi = float(sliced_drift["psi_max"].max()) if "psi_max" in sliced_drift.columns and sliced_drift["psi_max"].notna().any() else None
        peak_delta = "Feature attribution unavailable"
    else:
        peak_feature, peak_week = feature_psi.idxmax()
        peak_psi = float(feature_psi.loc[peak_feature, peak_week])
        peak_delta = f"{peak_feature} ({peak_week})"

    live_auc_series = (
        sliced_drift["retrain_model_auc_recent"].dropna()
        if "retrain_model_auc_recent" in sliced_drift.columns
        else pd.Series(dtype=float)
    )
    latest_auc = float(live_auc_series.iloc[-1]) if not live_auc_series.empty else None

    baseline_col = _resolve_baseline_auc_col(sliced_drift)
    if latest_auc is None:
        auc_delta = "Awaiting Label Lag release"
    elif baseline_col is not None:
        never_auc = float(sliced_drift[baseline_col].dropna().iloc[-1])
        auc_diff = latest_auc - never_auc
        auc_delta = f"{auc_diff:+.3f} vs never-retrain"
    else:
        auc_delta = "Baseline unavailable"

    latest_labeled = (
        int(sliced_drift["n_labeled"].iloc[-1])
        if "n_labeled" in sliced_drift.columns and pd.notna(sliced_drift["n_labeled"].iloc[-1])
        else 0
    )
    label_lag_weeks = active_config.label_delay_weeks

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric(
            label="Live AUC",
            value=format_auc(latest_auc) if latest_auc is not None else "Pending",
            delta=auc_delta,
            border=True,
            help="Strict prequential out-of-sample ROC-AUC computed on newly released ground-truth labels before any retraining fit.",
        )
    with c2:
        alert_threshold = DriftPolicy().psi_threshold_alert
        st.metric(
            label="Peak Feature PSI",
            value=format_psi(peak_psi) if peak_psi is not None else "Unavailable",
            delta=peak_delta,
            delta_color="inverse" if peak_psi is not None and peak_psi >= alert_threshold else "off",
            border=True,
            help="Population Stability Index (PSI) measures Covariate Drift between Reference Data and incoming weekly batches (>= 0.25 signals significant shift).",
        )
    with c3:
        st.metric(
            label="Performance Decay Trigger",
            value=f"{retrain_count} event{'s' if retrain_count != 1 else ''}",
            delta=f"Triggered Week {', '.join(str(w) for w in retrain_weeks)}" if retrain_weeks else "Monitoring",
            delta_color="normal" if retrain_weeks else "off",
            border=True,
            help=f"Supervised decision rule that fires retraining when recent Live AUC drops more than {active_config.auc_drop_threshold:.2f} below historical peak Live AUC.",
        )
    with c4:
        st.metric(
            label="Label Lag",
            value=f"{label_lag_weeks} weeks",
            delta=f"{format_count(latest_labeled)} labeled samples",
            delta_color="off",
            border=True,
            help="Two-week delay between observing customer features and receiving ground-truth churn outcomes.",
        )

    # Dual Monitoring Timeline Chart
    st.subheader("Dual Monitoring & Retraining Architecture")
    st.caption(
        f"Showing telemetry through {format_week_label(selected_week)} "
        f"(drift onset Week {active_config.drift_start_week}, trigger tolerance {active_config.auc_drop_threshold:.2f}). "
        "Unsupervised Population Stability Index (PSI) alerts immediately on incoming features; "
        "supervised retraining waits for Label Lag release."
    )
    fig_timeline = generate_drift_timeline_chart(
        sliced_drift,
        drift_start_week=active_config.drift_start_week,
    )
    st.plotly_chart(
        fig_timeline,
        width="stretch",
        alt=f"Weekly Live AUC and Mean PSI timeline through {format_week_label(selected_week)}",
    )

    # Retraining Events Comparison Table
    st.subheader("Retraining Events Comparison")
    events_df = build_retraining_events_table(sliced_drift, retraining_logs)
    if events_df.empty:
        st.caption(
            f"No Performance Decay Trigger events recorded through {format_week_label(selected_week)}."
        )
    else:
        st.dataframe(
            events_df,
            hide_index=True,
            width="stretch",
            alt=f"Retraining events comparison through {format_week_label(selected_week)}",
        )

    # Detailed Diagnostics Tabs
    tab_psi, tab_decay, tab_audit = st.tabs(
        ["Feature PSI Heatmap", "Exponential Sample Decay", "Weekly Audit Log"]
    )

    with tab_psi:
        st.caption(
            "Population Stability Index (PSI) by feature and week: < 0.10 stable, 0.10–0.25 moderate shift, >= 0.25 significant Covariate Drift."
        )
        if not sliced_psi.empty:
            fig_heatmap = generate_psi_heatmap(sliced_psi)
            st.plotly_chart(
                fig_heatmap,
                width="stretch",
                alt=f"Feature-by-week Population Stability Index heatmap through {format_week_label(selected_week)}",
            )
        else:
            st.info("Feature-level weekly PSI breakdown is unavailable for this run.")

    with tab_decay:
        col_decay, col_text = st.columns([3, 2])
        with col_decay:
            decay_rate_slider = st.slider(
                "Exponential Sample Decay factor",
                0.50,
                1.00,
                float(active_config.sample_decay_rate),
                0.05,
                help="Discount factor applied per week of sample age (w = rate^weeks_old) during retraining.",
            )
            fig_decay = generate_sample_decay_curve(decay_rate=decay_rate_slider)
            st.plotly_chart(
                fig_decay,
                width="stretch",
                alt=f"Exponential Sample Decay weight curve for rate {decay_rate_slider:.2f}",
            )
        with col_text:
            st.markdown("##### ADR 0001 Weighting Rationale")
            st.markdown(
                f"""
                - **Post-drift adaptation**: After Covariate Drift and Concept Drift begin at Week {active_config.drift_start_week}, older batches reflect stale patterns.
                - **Exponential Sample Decay (`{decay_rate_slider:.2f}^weeks_old`)**: Retains historical volume while downweighting older weeks so recent post-drift labels steer decision boundaries.
                - **Effective weight**: At rate **{decay_rate_slider:.2f}**, 4-week-old samples receive **{decay_rate_slider**4:.1%}** weight relative to current-week samples.
                """
            )

    with tab_audit:
        table_cols = ["week", "n_labeled", "psi_mean", "psi_max", "psi_status"]
        table_headers = ["Week", "Labeled Samples", "Mean PSI", "Max PSI", "PSI Status"]
        if baseline_col is not None:
            table_cols.append(baseline_col)
            table_headers.append(
                "Never-Retrain Live AUC"
                if baseline_col == "never_retrain_auc_live"
                else "Never-Retrain Ref AUC"
            )
        table_cols.extend(["retrain_model_auc_recent", "retrained", "trigger_reason"])
        table_headers.extend(["Retrained Live AUC", "Retrained", "Trigger Reason"])
        display_df = sliced_drift[table_cols].copy()
        display_df.columns = table_headers
        audit_column_config: dict[str, Any] = {
            "Mean PSI": st.column_config.NumberColumn("Mean PSI", format="%.2f"),
            "Max PSI": st.column_config.NumberColumn("Max PSI", format="%.2f"),
            "Retrained Live AUC": st.column_config.NumberColumn("Retrained Live AUC", format="%.3f"),
        }
        if baseline_col is not None:
            baseline_header = (
                "Never-Retrain Live AUC"
                if baseline_col == "never_retrain_auc_live"
                else "Never-Retrain Ref AUC"
            )
            audit_column_config[baseline_header] = st.column_config.NumberColumn(
                baseline_header, format="%.3f"
            )
        st.dataframe(
            display_df,
            hide_index=True,
            width="stretch",
            column_config=audit_column_config,
            alt=f"Weekly drift and retraining audit log through {format_week_label(selected_week)}",
        )


def render_drift_monitor_page() -> None:
    """Render the standalone Drift & Retraining Monitor page."""
    render_page_header(
        "Drift & retraining",
        "Dual Monitoring & Retraining Architecture tracking Population Stability Index (PSI), Label Lag, and Live AUC.",
    )
    render_drift_section()


if __name__ == "__main__":
    render_drift_monitor_page()
