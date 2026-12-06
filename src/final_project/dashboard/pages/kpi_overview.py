"""Executive overview — holdout KPIs, grounded retention ROI calculator, and risk concentration."""

from __future__ import annotations

import logging
from typing import Literal

import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import roc_auc_score
import streamlit as st

from final_project.dashboard.copilot_drawer import render_copilot_header_controls
from final_project.dashboard.state import (
    CONTRACT_OPTIONS,
    ModelArtifactLoadError,
    compute_grounded_holdout_roi,
    compute_holdout_financial_impact,
    load_metadata,
    load_model_bundle,
    load_scored_holdout_cohort,
)
from final_project.dashboard.styles import (
    CHART_HEIGHT_COMPACT,
    RISK_HEX_COLORS,
    format_auc,
    format_count,
    format_currency_whole,
    format_prob,
    render_missing_model_error,
    render_page_header,
    style_plotly_figure,
)
from final_project.domain.cost import CostMatrix

logger = logging.getLogger(__name__)

_RISK_TIER_ORDER: tuple[str, ...] = ("High", "Medium", "Low")

_TARGETING_MODE_MAP: dict[str, Literal["high_only", "high_and_medium", "top_k"]] = {
    "High only": "high_only",
    "High + Medium": "high_and_medium",
    "Top-K capacity": "top_k",
}

_VALUE_BASIS_MAP: dict[str, Literal["annualized_revenue", "cltv"]] = {
    "Annualized Revenue": "annualized_revenue",
    "CLTV": "cltv",
}


def generate_contract_risk_chart(cohort_df: pd.DataFrame) -> go.Figure:
    """Generate a light-mode stacked bar chart of Operational Risk Tiers by contract type."""
    fig = go.Figure()
    if cohort_df.empty or "contract" not in cohort_df.columns or "risk_tier" not in cohort_df.columns:
        style_plotly_figure(fig, height=CHART_HEIGHT_COMPACT)
        fig.update_layout(barmode="stack", xaxis_title="Contract type", yaxis_title="Accounts")
        return fig

    counts = cohort_df.groupby(["contract", "risk_tier"]).size().unstack(fill_value=0)
    ordered_contracts = [c for c in CONTRACT_OPTIONS if c in counts.index] + [
        str(c) for c in counts.index if c not in CONTRACT_OPTIONS
    ]
    counts = counts.reindex(ordered_contracts, fill_value=0)

    for tier in _RISK_TIER_ORDER:
        if tier in counts.columns:
            fig.add_trace(
                go.Bar(
                    name=f"{tier} risk",
                    x=counts.index.tolist(),
                    y=counts[tier].astype(int).tolist(),
                    marker_color=RISK_HEX_COLORS[tier],
                    hovertemplate="<b>%{x}</b><br>%{fullData.name}: %{y:,} accounts<extra></extra>",
                )
            )

    style_plotly_figure(fig, height=CHART_HEIGHT_COMPACT)
    fig.update_layout(
        barmode="stack",
        xaxis_title="Contract type",
        yaxis_title="Accounts",
    )
    return fig


def _compute_holdout_roc_auc(cohort_df: pd.DataFrame, meta: dict[str, object]) -> float | None:
    """Compute holdout ROC-AUC when both classes are present, else fall back to metadata."""
    if (
        not cohort_df.empty
        and "actual_churn" in cohort_df.columns
        and "churn_prob" in cohort_df.columns
        and cohort_df["actual_churn"].nunique() >= 2
    ):
        return float(roc_auc_score(cohort_df["actual_churn"], cohort_df["churn_prob"]))
    meta_auc = meta.get("holdout_roc_auc")
    if isinstance(meta_auc, (int, float)):
        return float(meta_auc)
    return None


def _build_concentration_takeaway(cohort_df: pd.DataFrame, high_n: int) -> tuple[str, str]:
    """Return a dynamic takeaway-first caption and data-grounded chart alt text."""
    mtm_high = int(
        ((cohort_df["contract"] == "Month-to-month") & (cohort_df["risk_tier"] == "High")).sum()
    )
    med_n = int((cohort_df["risk_tier"] == "Medium").sum())
    low_n = int((cohort_df["risk_tier"] == "Low").sum())

    if high_n > 0:
        mtm_share = (mtm_high / high_n) * 100.0
        takeaway = (
            f"Month-to-month contracts account for **{mtm_share:.1f}%** of High-risk accounts "
            f"({format_count(mtm_high)} of {format_count(high_n)}) — contract upgrades are the "
            "highest-leverage retention action."
        )
        alt_text = (
            f"Stacked bar chart of {format_count(len(cohort_df))} holdout accounts by contract type "
            f"and Operational Risk Tier ({format_count(high_n)} High, {format_count(med_n)} Medium, "
            f"{format_count(low_n)} Low); Month-to-month contracts hold {mtm_share:.1f}% of High-risk accounts."
        )
    else:
        takeaway = (
            "No accounts currently sit in the High-risk Operational Risk Tier across Month-to-month, "
            "One year, or Two year contracts."
        )
        alt_text = (
            f"Stacked bar chart of {format_count(len(cohort_df))} holdout accounts by contract type "
            f"and Operational Risk Tier (0 High, {format_count(med_n)} Medium, {format_count(low_n)} Low)."
        )
    return takeaway, alt_text


def render_kpi_overview_page() -> None:
    """Render the light-mode Executive overview page."""
    try:
        cohort_df, X_test, y_test, cutoff = load_scored_holdout_cohort()
        bundle = load_model_bundle()
        meta = load_metadata()
    except (ModelArtifactLoadError, OSError, ValueError) as exc:
        logger.error("Failed to load scored holdout cohort or model bundle: %s", exc, exc_info=True)
        render_missing_model_error(str(exc))
        return

    if cohort_df is None or cohort_df.empty or X_test is None or len(X_test) == 0 or bundle is None:
        render_missing_model_error("Scored holdout dataset or model bundle is empty.")
        return

    impact = compute_holdout_financial_impact(bundle, X_test, y_test)
    holdout_auc = _compute_holdout_roc_auc(cohort_df, meta)
    default_costs = CostMatrix()

    holdout_n = len(cohort_df)
    high_n = int((cohort_df["risk_tier"] == "High").sum())
    med_n = int((cohort_df["risk_tier"] == "Medium").sum())
    high_share = (high_n / holdout_n) * 100.0
    med_share = (med_n / holdout_n) * 100.0

    render_page_header(
        "Executive overview",
        (
            f"Snapshot of {format_count(holdout_n)} scored holdout accounts — cost savings, "
            "grounded retention ROI, and where churn risk concentrates."
        ),
        right_slot=lambda: render_copilot_header_controls("Executive overview"),
    )

    # ── 4 equal-width bordered KPI cards ──
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    k1.metric(
        "Projected cost savings",
        format_currency_whole(impact["net_savings"]),
        f"-{impact['pct_reduction']:.1f}% vs 0.50 cutoff",
        border=True,
        help=(
            f"Holdout savings (N={format_count(impact['total_holdout_samples'])}) from applying the "
            f"Cost-Optimal Cutoff (τ = {cutoff:.2f}) instead of a 0.50 cutoff under "
            f"${default_costs.cost_fn:,.0f} per missed Churner vs ${default_costs.cost_fp:,.0f} outreach cost."
        ),
    )
    k2.metric(
        "High-risk accounts",
        format_count(high_n),
        f"{high_share:.1f}% specialist outreach",
        delta_color="off",
        border=True,
        help=(
            "Operational Risk Tier High (predicted churn probability p >= 50.0%). "
            "Recommended for priority specialist outreach."
        ),
    )
    k3.metric(
        "Medium-risk accounts",
        format_count(med_n),
        f"{med_share:.1f}% automated nurture",
        delta_color="off",
        border=True,
        help=(
            f"Operational Risk Tier Medium (τ = {format_prob(cutoff)} <= p < 50.0%). "
            f"Recommended for automated low-touch nurture with a ${default_costs.cost_fp:,.0f} soft retention offer."
        ),
    )
    k4.metric(
        "Model accuracy (ROC-AUC)",
        format_auc(holdout_auc) if holdout_auc is not None else "Unavailable",
        f"N={format_count(holdout_n)} holdout",
        delta_color="off",
        border=True,
        help=(
            "Holdout ROC-AUC measures ranking discrimination: the probability that the model assigns "
            "a higher churn score to an actual Churner than to a retained customer on unseen data."
        ),
    )

    st.space("medium")

    # ── Side-by-side equal-height workspace cards ──
    roi_col, chart_col = st.columns([1.15, 1], gap="large")

    with roi_col:
        with st.container(border=True, height="stretch"):
            header_left, header_right = st.columns([3, 1.3], vertical_alignment="center")
            header_left.subheader("Retention ROI calculator")
            with header_right:
                with st.popover("Assumptions", icon=":material/tune:", width="stretch"):
                    basis_label = (
                        st.segmented_control(
                            "Customer value basis",
                            list(_VALUE_BASIS_MAP.keys()),
                            default="Annualized Revenue",
                            key="exec_roi_basis",
                            help=(
                                "Annualized Revenue = 12 × Monthly Charges. "
                                "CLTV = Customer Lifetime Value from the scored holdout cohort."
                            ),
                        )
                        or "Annualized Revenue"
                    )
                    offer_cost = st.number_input(
                        "Outreach cost ($ / account)",
                        min_value=0.0,
                        max_value=200.0,
                        value=float(default_costs.cost_fp),
                        step=5.0,
                        key="exec_roi_offer_cost",
                        help="Direct incentive or outreach cost per targeted account (default $20).",
                    )
                    scale_full_base = st.toggle(
                        "Scale ×5.0 to full base (7,043 accounts)",
                        value=False,
                        key="exec_roi_scale_full_base",
                        help=(
                            "The holdout slice is 20% of the 7,043-account base. "
                            "Toggle on to extrapolate holdout expected value ×5.0."
                        ),
                    )
                    st.caption(
                        "**Formula:** `Σ(p_i × save_rate × value_i) − outreach_cost × targeted`"
                    )

            st.caption(
                "Expected-value retention ROI grounded on scored holdout churn probabilities."
            )

            mode_label = (
                st.segmented_control(
                    "Targeting mode",
                    list(_TARGETING_MODE_MAP.keys()),
                    default="High only",
                    key="exec_roi_targeting_mode",
                    help=(
                        "Select Operational Risk Tier High only, High + Medium tiers, "
                        "or a custom Top-K campaign capacity."
                    ),
                )
                or "High only"
            )
            targeting_mode = _TARGETING_MODE_MAP[mode_label]

            top_k: int | None = None
            if targeting_mode == "top_k":
                if holdout_n > 1:
                    default_k = min(max(1, round(holdout_n * 0.2)), holdout_n)
                    top_k = st.slider(
                        "Campaign capacity (accounts)",
                        min_value=1,
                        max_value=holdout_n,
                        value=default_k,
                        step=1,
                        key="exec_roi_top_k",
                        help="Number of highest-risk holdout accounts targeted for outreach.",
                    )
                else:
                    top_k = holdout_n

            save_rate_pct = st.slider(
                "Intervention save rate (%)",
                min_value=5,
                max_value=75,
                value=35,
                step=5,
                key="exec_roi_save_rate",
                help="Share of targeted Churner accounts expected to accept the offer and remain retained.",
            )

            roi = compute_grounded_holdout_roi(
                cohort_df,
                targeting_mode=targeting_mode,
                top_k=top_k,
                save_rate=save_rate_pct / 100.0,
                offer_cost=offer_cost,
                value_basis=_VALUE_BASIS_MAP[basis_label],
                scale_full_base=scale_full_base,
            )

            st.divider()

            p1, p2, p3 = st.columns(3, gap="small")
            p1.metric(
                "Net Value Protected",
                format_currency_whole(roi.net_value_protected),
                border=False,
            )
            p2.metric(
                "Net ROI %",
                f"{roi.net_roi_pct:,.1f}%",
                border=False,
            )
            p3.metric(
                "Gross Return Multiple",
                f"{roi.gross_return_multiple:.2f}×",
                border=False,
            )

            s1, s2, s3 = st.columns(3, gap="small")
            s1.metric(
                "Targeted accounts",
                format_count(roi.targeted_count),
                border=False,
            )
            s2.metric(
                "Expected Churners Reached",
                f"{roi.expected_churners_reached:,.1f}",
                border=False,
            )
            s3.metric(
                "Campaign Cost",
                format_currency_whole(roi.campaign_cost),
                border=False,
            )

            if scale_full_base:
                st.caption(
                    f"Holdout extrapolation: scaled ×{roi.scale_factor:.1f} from the "
                    f"{format_count(roi.holdout_size)}-account holdout slice to the full "
                    "7,043-account base, assuming the same risk and value distribution."
                )

    with chart_col:
        with st.container(border=True, height="stretch"):
            st.subheader("Where churn risk concentrates")
            takeaway, alt_text = _build_concentration_takeaway(cohort_df, high_n)
            st.caption(takeaway)
            fig = generate_contract_risk_chart(cohort_df)
            st.plotly_chart(fig, width="stretch", alt=alt_text)


if __name__ == "__main__":
    render_kpi_overview_page()
