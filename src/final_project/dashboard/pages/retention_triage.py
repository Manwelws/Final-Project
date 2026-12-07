"""Customer triage view: searchable holdout queue, account dossier, SHAP drivers, and What-If simulation."""

from __future__ import annotations

from collections.abc import Sequence
import logging
from typing import Any

import httpx
import pandas as pd
import plotly.graph_objects as go
from pydantic import ValidationError
import streamlit as st

from final_project.analytics import SHAPShiftEntry, WHAT_IF_LEVERS, WhatIfResult
from final_project.dashboard.copilot_drawer import (
    get_api_base_url,
    probe_api_connected,
    render_copilot_header_controls,
)
from final_project.dashboard.state import (
    CONTRACT_OPTIONS,
    PAYMENT_METHOD_OPTIONS,
    YES_NO_OPTIONS,
    ModelArtifactLoadError,
    decode_encoded_row_to_profile,
    evaluate_what_if_scenario,
    load_model_bundle,
    load_scored_holdout_cohort,
    load_shap_explainer,
)
from final_project.dashboard.styles import (
    CHART_HEIGHT_COMPACT,
    COLORS,
    format_count,
    format_currency_whole,
    format_monthly_charge,
    format_pp_delta,
    format_prob,
    render_missing_model_error,
    render_page_header,
    style_plotly_figure,
)
from final_project.domain.cost import CostMatrix
from final_project.domain.risk import HIGH_RISK_THRESHOLD, get_risk_playbook
from final_project.explainability import CustomerExplanation, explain_customer_instance
from final_project.registry import ModelBundle
from final_project.serving.adapter import encode_raw_profile
from final_project.serving.schemas import CustomerExplainResponse, SinglePredictionResponse

logger = logging.getLogger(__name__)


def score_customer_profile(
    profile_dict: dict[str, Any],
    bundle: ModelBundle | None = None,
    use_api: bool = False,
    api_url: str = "http://localhost:8000",
) -> tuple[float, int, str, float, pd.DataFrame]:
    """Score a raw customer profile and return (prob, binary_pred, risk_tier, cutoff, encoded_df)."""
    encoded_df = encode_raw_profile(profile_dict)

    if use_api:
        try:
            import httpx
        except ImportError as exc:
            logger.debug("HTTP client unavailable, falling back to local ModelBundle: %s", exc)
        else:
            try:
                resp = httpx.post(f"{api_url}/predict", json=profile_dict, timeout=2.0)
                if resp.status_code == 200:
                    data = resp.json()
                    return (
                        float(data["churn_probability"]),
                        int(data["churn_prediction"]),
                        str(data["risk_tier"]),
                        float(data["threshold_applied"]),
                        encoded_df,
                    )
            except (httpx.RequestError, KeyError, TypeError, ValueError) as exc:
                logger.debug("API predict call failed, falling back to local ModelBundle: %s", exc)

    active_bundle = bundle if bundle is not None else load_model_bundle()
    risk_pred = active_bundle.predict_risk(encoded_df)
    return (
        float(risk_pred.probabilities[0]),
        int(risk_pred.predictions[0]),
        str(risk_pred.risk_tiers[0]),
        float(risk_pred.threshold_applied),
        encoded_df,
    )


def _encoded_row_to_feature_payload(row_encoded: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Build a CustomerPredictionRequest-compatible 27-feature payload from a 1-row DataFrame."""
    row = row_encoded.iloc[0]
    return {"features": {str(col): float(val) for col, val in row.items()}}


def _parse_explain_response(payload: Any) -> CustomerExplanation:
    """Parse a FastAPI CustomerExplainResponse JSON payload into a CustomerExplanation."""
    parsed = CustomerExplainResponse.model_validate(payload)
    return CustomerExplanation(
        churn_probability=float(parsed.churn_probability),
        base_value=float(parsed.base_value),
        risk_drivers=[(d.parent_feature, float(d.shap_impact)) for d in parsed.risk_drivers],
        protective_factors=[(d.parent_feature, float(d.shap_impact)) for d in parsed.protective_factors],
        raw_shap_values={},
        attribution_method=str(parsed.attribution_method),
    )


def explain_customer_via_api_or_local(
    row_encoded: pd.DataFrame,
    *,
    bundle: ModelBundle,
    explainer: Any | None = None,
    use_api: bool = False,
    api_url: str | None = None,
) -> CustomerExplanation:
    """Compute a customer SHAP explanation via POST /explain when connected, falling back locally."""
    if use_api:
        endpoint = f"{get_api_base_url(api_url)}/explain"
        try:
            resp = httpx.post(
                endpoint,
                json=_encoded_row_to_feature_payload(row_encoded),
                timeout=5.0,
            )
            if resp.status_code == 200:
                return _parse_explain_response(resp.json())
            logger.debug(
                "API explain returned HTTP %s from %s; falling back to local SHAP.",
                resp.status_code,
                endpoint,
            )
        except (httpx.RequestError, ValidationError, ValueError, TypeError, KeyError) as exc:
            logger.debug("API explain call failed (%s); falling back to local SHAP.", exc)

    return explain_customer_instance(bundle.model, row_encoded, explainer=explainer)


def _compute_top_shap_shifts(
    before_explanation: CustomerExplanation,
    after_explanation: CustomerExplanation,
    top_k_shifts: int,
) -> list[SHAPShiftEntry]:
    """Compute top-k signed parent-feature SHAP shifts between before and after explanations."""
    before_map: dict[str, float] = {}
    for feat, val in before_explanation.risk_drivers:
        before_map[feat] = before_map.get(feat, 0.0) + float(val)
    for feat, val in before_explanation.protective_factors:
        before_map[feat] = before_map.get(feat, 0.0) + float(val)

    after_map: dict[str, float] = {}
    for feat, val in after_explanation.risk_drivers:
        after_map[feat] = after_map.get(feat, 0.0) + float(val)
    for feat, val in after_explanation.protective_factors:
        after_map[feat] = after_map.get(feat, 0.0) + float(val)

    all_features = sorted(set(before_map) | set(after_map))
    shifts = [
        SHAPShiftEntry(
            feature=feat,
            before_shap=before_map.get(feat, 0.0),
            after_shap=after_map.get(feat, 0.0),
            delta_shap=after_map.get(feat, 0.0) - before_map.get(feat, 0.0),
        )
        for feat in all_features
    ]
    shifts.sort(key=lambda entry: (-abs(entry.delta_shap), entry.feature))
    return shifts[:top_k_shifts]


def evaluate_what_if_via_api_or_local(
    base_profile: dict[str, Any],
    overrides: dict[str, Any],
    *,
    bundle: ModelBundle,
    base_explanation: CustomerExplanation | None = None,
    explainer: Any | None = None,
    top_k_shifts: int = 3,
    use_api: bool = False,
    api_url: str | None = None,
) -> WhatIfResult:
    """Evaluate a 5-lever What-If counterfactual via FastAPI /predict + /explain with silent local fallback."""
    if top_k_shifts < 0:
        raise ValueError(f"top_k_shifts must be >= 0, got {top_k_shifts!r}")

    if use_api:
        base_url = get_api_base_url(api_url)
        modified_profile = dict(base_profile)
        for lever in WHAT_IF_LEVERS:
            if lever in overrides:
                modified_profile[lever] = overrides[lever]

        try:
            before_df = encode_raw_profile(base_profile)
            after_df = encode_raw_profile(modified_profile)
            after_payload = _encoded_row_to_feature_payload(after_df)

            pred_resp = httpx.post(f"{base_url}/predict", json=after_payload, timeout=5.0)
            if pred_resp.status_code != 200:
                logger.debug(
                    "API predict returned HTTP %s during What-If; falling back locally.",
                    pred_resp.status_code,
                )
            else:
                parsed_pred = SinglePredictionResponse.model_validate(pred_resp.json())
                exp_resp = httpx.post(f"{base_url}/explain", json=after_payload, timeout=5.0)
                if exp_resp.status_code != 200:
                    logger.debug(
                        "API explain returned HTTP %s during What-If; falling back locally.",
                        exp_resp.status_code,
                    )
                else:
                    after_exp = _parse_explain_response(exp_resp.json())
                    before_risk = bundle.predict_risk(before_df)
                    before_prob = float(before_risk.probabilities[0])
                    after_prob = float(parsed_pred.churn_probability)
                    before_tier = str(before_risk.risk_tiers[0])
                    after_tier = str(parsed_pred.risk_tier)
                    cutoff = float(parsed_pred.threshold_applied)
                    resolved_before_exp = (
                        base_explanation
                        if base_explanation is not None
                        else explain_customer_via_api_or_local(
                            before_df,
                            bundle=bundle,
                            explainer=explainer,
                            use_api=True,
                            api_url=base_url,
                        )
                    )
                    return WhatIfResult(
                        before_prob=before_prob,
                        after_prob=after_prob,
                        delta_pp=(after_prob - before_prob) * 100.0,
                        before_tier=before_tier,
                        after_tier=after_tier,
                        cutoff=cutoff,
                        before_explanation=resolved_before_exp,
                        after_explanation=after_exp,
                        top_shap_shifts=_compute_top_shap_shifts(
                            resolved_before_exp, after_exp, top_k_shifts
                        ),
                    )
        except (httpx.RequestError, ValidationError, ValueError, TypeError, KeyError) as exc:
            logger.debug("API What-If call failed (%s); falling back locally.", exc)

    return evaluate_what_if_scenario(
        base_profile,
        overrides,
        bundle=bundle,
        base_explanation=base_explanation,
        explainer=explainer,
        top_k_shifts=top_k_shifts,
    )


def filter_triage_cohort(
    cohort_df: pd.DataFrame,
    *,
    search_query: str = "",
    risk_tiers: Sequence[str] | None = None,
    contract: str = "All",
) -> pd.DataFrame:
    """Filter the scored holdout cohort by Customer ID, Operational Risk Tier, and Contract."""
    filtered = cohort_df.copy()
    if risk_tiers is not None:
        filtered = filtered[filtered["risk_tier"].isin(list(risk_tiers))]
    if contract and contract != "All":
        filtered = filtered[filtered["contract"] == contract]
    query = search_query.strip()
    if query:
        filtered = filtered[
            filtered["customer_id"].astype(str).str.contains(query, case=False, na=False, regex=False)
        ]
    return filtered.reset_index(drop=True)


def generate_attribution_bar_chart(
    risk_drivers: list[tuple[str, float]],
    protective_factors: list[tuple[str, float]],
    top_n: int = 6,
) -> go.Figure:
    """Generate a light-mode horizontal probability-space SHAP bar chart."""
    selected_drivers = risk_drivers[:top_n]
    selected_protective = protective_factors[:top_n]
    all_factors = selected_protective[::-1] + selected_drivers

    if not all_factors:
        all_factors = [("Baseline Model Prior", 0.0)]

    names = [factor[0] for factor in all_factors]
    values = [float(factor[1]) for factor in all_factors]
    bar_colors = [COLORS["danger"] if val >= 0 else COLORS["success"] for val in values]
    text_labels = [f"{val:+.3f}" for val in values]

    fig = go.Figure(
        go.Bar(
            y=names,
            x=values,
            orientation="h",
            marker=dict(color=bar_colors),
            text=text_labels,
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>SHAP impact: %{x:+.4f}<extra></extra>",
        )
    )

    style_plotly_figure(fig, height=CHART_HEIGHT_COMPACT)
    fig.update_layout(
        margin=dict(l=16, r=48, t=20, b=44),
        xaxis_title="Probability-space SHAP contribution (Churn risk impact)",
        yaxis_title=None,
        xaxis=dict(
            zeroline=True,
            zerolinecolor=COLORS["gray"],
            zerolinewidth=1.5,
            showgrid=True,
            gridcolor=COLORS["border"],
        ),
        yaxis=dict(showgrid=False),
    )
    return fig


def generate_retention_recommendations(
    profile: dict[str, Any],
    risk_drivers: list[tuple[str, float]],
) -> list[dict[str, str]]:
    """Produce plain-English retention recommendations tailored to customer attributes and drivers."""
    recommendations: list[dict[str, str]] = []
    driver_names = {item[0] for item in risk_drivers[:6]}

    contract_val = str(profile.get("contract", "")).lower()
    if "month-to-month" in contract_val or "Contract" in driver_names:
        recommendations.append(
            {
                "priority": "High",
                "strategy": "Annual Contract Commitment Offer",
                "action": "Offer a 12-month contract transition with a 15% introductory credit for 6 months.",
                "expected_impact": "Reduces month-to-month volatility and locks in long-term retention.",
            }
        )

    payment_val = str(profile.get("payment_method", "")).lower()
    if "electronic check" in payment_val or "Payment Method" in driver_names:
        recommendations.append(
            {
                "priority": "High",
                "strategy": "AutoPay Billing Migration",
                "action": "Enroll the customer in automatic bank transfer or credit card billing with a $25 credit.",
                "expected_impact": "Removes manual monthly payment friction that correlates with higher churn.",
            }
        )

    tech_support = str(profile.get("tech_support", "")).lower()
    online_sec = str(profile.get("online_security", "")).lower()
    if (
        tech_support in ("no", "0", "false")
        or online_sec in ("no", "0", "false")
        or "Tech Support" in driver_names
        or "Online Security" in driver_names
    ):
        recommendations.append(
            {
                "priority": "High",
                "strategy": "Tech Support & Online Security Bundle",
                "action": "Provide a 6-month complimentary bundle of Tech Support and Online Security.",
                "expected_impact": "Increases service stickiness and lowers support-driven churn risk.",
            }
        )

    monthly_chg = float(profile.get("monthly_charges", 0.0))
    if monthly_chg >= 85.0 or "Monthly Charges" in driver_names:
        recommendations.append(
            {
                "priority": "Medium",
                "strategy": "Plan Right-Sizing & Loyalty Credit",
                "action": "Review the current plan tier and offer a 3-month $15/mo loyalty bill credit.",
                "expected_impact": "Relieves price sensitivity while keeping the account on its current tier.",
            }
        )

    tenure = float(profile.get("tenure_months", 0.0))
    if tenure <= 6.0 or "Tenure Months" in driver_names:
        recommendations.append(
            {
                "priority": "High" if tenure <= 3.0 else "Medium",
                "strategy": "Early-Tenure Onboarding Check-In",
                "action": "Schedule a customer success check-in within 48 hours to resolve early friction.",
                "expected_impact": "Stabilizes newer accounts during the highest-risk onboarding window.",
            }
        )

    if not recommendations:
        recommendations.append(
            {
                "priority": "Low",
                "strategy": "Standard Loyalty Track",
                "action": "Continue quarterly satisfaction check-ins and tenure milestone rewards.",
                "expected_impact": "Preserves account satisfaction and protects lifetime value.",
            }
        )

    return recommendations


_DEFAULT_RISK_TIERS: list[str] = ["High", "Medium", "Low"]
_CONTRACT_FILTER_OPTIONS: list[str] = ["All", *CONTRACT_OPTIONS]
_MIN_MONTHLY_CHARGE: float = 18.0
_MAX_MONTHLY_CHARGE: float = 130.0


def _reset_triage_filters() -> None:
    """Reset Customer triage filter widget keys to their defaults."""
    st.session_state["triage_search"] = ""
    st.session_state["triage_tiers"] = list(_DEFAULT_RISK_TIERS)
    st.session_state["triage_contract"] = "All"


def _clamp_monthly_charge(value: float) -> float:
    """Clamp a monthly charge value into the supported What-If slider bounds."""
    return min(max(float(value), _MIN_MONTHLY_CHARGE), _MAX_MONTHLY_CHARGE)


def _reset_what_if_state(customer_id: str, profile: dict[str, Any]) -> None:
    """Reset all 5 Counterfactual What-If lever keys to the active customer's actual values."""
    st.session_state["triage_whatif_customer_id"] = customer_id
    st.session_state["triage_whatif_contract"] = (
        str(profile["contract"]) if profile.get("contract") in CONTRACT_OPTIONS else CONTRACT_OPTIONS[0]
    )
    st.session_state["triage_whatif_monthly_charges"] = _clamp_monthly_charge(
        float(profile.get("monthly_charges", _MIN_MONTHLY_CHARGE))
    )
    st.session_state["triage_whatif_tech_support"] = (
        str(profile["tech_support"]) if profile.get("tech_support") in YES_NO_OPTIONS else "No"
    )
    st.session_state["triage_whatif_online_security"] = (
        str(profile["online_security"]) if profile.get("online_security") in YES_NO_OPTIONS else "No"
    )
    st.session_state["triage_whatif_payment_method"] = (
        str(profile["payment_method"])
        if profile.get("payment_method") in PAYMENT_METHOD_OPTIONS
        else PAYMENT_METHOD_OPTIONS[0]
    )


def _render_what_if_simulator(
    customer_id: str,
    profile: dict[str, Any],
    explanation: CustomerExplanation,
    bundle: ModelBundle,
    explainer: Any,
    *,
    use_api: bool = False,
    api_url: str | None = None,
) -> None:
    """Render the ephemeral 5-lever Counterfactual What-If simulator and Top-3 SHAP driver shifts."""
    if st.session_state.get("triage_whatif_customer_id") != customer_id:
        _reset_what_if_state(customer_id, profile)

    with st.expander("Counterfactual What-If simulation", expanded=True, icon=":material/tune:"):
        st.caption(
            "Test retention levers ephemerally without altering the scored holdout record."
        )

        w_col1, w_col2 = st.columns(2, gap="small")
        with w_col1:
            contract = st.selectbox(
                "Contract",
                options=list(CONTRACT_OPTIONS),
                key="triage_whatif_contract",
            )
            tech_support = st.selectbox(
                "Tech Support",
                options=list(YES_NO_OPTIONS),
                key="triage_whatif_tech_support",
            )
        with w_col2:
            payment_method = st.selectbox(
                "Payment Method",
                options=list(PAYMENT_METHOD_OPTIONS),
                key="triage_whatif_payment_method",
            )
            online_security = st.selectbox(
                "Online Security",
                options=list(YES_NO_OPTIONS),
                key="triage_whatif_online_security",
            )

        monthly_charges = st.slider(
            "Monthly Charges ($)",
            min_value=_MIN_MONTHLY_CHARGE,
            max_value=_MAX_MONTHLY_CHARGE,
            step=0.50,
            format="$%.2f",
            key="triage_whatif_monthly_charges",
        )

        st.button(
            "Reset to actual",
            on_click=_reset_what_if_state,
            args=(customer_id, profile),
            key="triage_whatif_reset",
        )

        safe_base_profile = dict(profile)
        for non_neg_key in ("tenure_months", "monthly_charges", "total_charges", "cltv"):
            safe_base_profile[non_neg_key] = max(0.0, float(safe_base_profile.get(non_neg_key, 0.0)))

        overrides = {
            "contract": contract,
            "monthly_charges": monthly_charges,
            "tech_support": tech_support,
            "online_security": online_security,
            "payment_method": payment_method,
        }
        what_if = evaluate_what_if_via_api_or_local(
            safe_base_profile,
            overrides,
            bundle=bundle,
            base_explanation=explanation,
            explainer=explainer,
            top_k_shifts=3,
            use_api=use_api,
            api_url=api_url,
        )
        after_playbook = get_risk_playbook(what_if.after_tier)

        res_col1, res_col2 = st.columns([1.2, 0.8], gap="small")
        with res_col1:
            st.metric(
                label=f"Simulated Churn risk ({format_prob(what_if.before_prob)} -> {format_prob(what_if.after_prob)})",
                value=format_prob(what_if.after_prob),
                delta=format_pp_delta(what_if.delta_pp),
                delta_color="inverse",
                border=False,
            )
        with res_col2:
            st.caption("Updated Operational Risk Tier")
            st.badge(
                f"{after_playbook.label} · {format_prob(what_if.after_prob)}",
                color=after_playbook.badge_color,
            )

        shifts_rows = [
            {
                "Feature": entry.feature,
                "Before": f"{entry.before_shap:+.3f}",
                "After": f"{entry.after_shap:+.3f}",
                "Shift": f"{entry.delta_shap:+.3f}",
            }
            for entry in what_if.top_shap_shifts
        ]
        st.caption("Top-3 SHAP driver shifts (probability-space)")
        st.dataframe(
            pd.DataFrame(shifts_rows, columns=["Feature", "Before", "After", "Shift"]),
            hide_index=True,
            width="stretch",
            alt=(
                f"Top-3 probability-space SHAP driver shifts for customer {customer_id} "
                f"moving predicted Churn risk from {format_prob(what_if.before_prob)} "
                f"to {format_prob(what_if.after_prob)} ({format_pp_delta(what_if.delta_pp)})."
            ),
        )


def _render_differentiated_playbook(
    risk_tier: str,
    profile: dict[str, Any],
    risk_drivers: list[tuple[str, float]],
    cutoff: float,
) -> None:
    """Render tier-differentiated retention playbook (High crimson, Medium amber, Low emerald)."""
    cost = CostMatrix()
    playbook = get_risk_playbook(risk_tier)

    if risk_tier == "High":
        st.error(
            f"Predicted Churn probability is at or above {format_prob(HIGH_RISK_THRESHOLD)}. "
            f"{playbook.action_summary} (Offer budget {format_currency_whole(cost.cost_fp)} "
            f"vs {format_currency_whole(cost.cost_fn)} expected missed-churn penalty).",
            icon=":material/support_agent:",
            title=f"{playbook.label} · {playbook.action_title}",
        )
    elif risk_tier == "Medium":
        st.warning(
            f"Predicted Churn probability sits between the cost-optimal cutoff ({format_prob(cutoff)}) "
            f"and {format_prob(HIGH_RISK_THRESHOLD)}. {playbook.action_summary}",
            icon=":material/mark_email_unread:",
            title=f"{playbook.label} · {playbook.action_title}",
        )
    else:
        st.success(
            f"Predicted Churn probability is below the cost-optimal cutoff ({format_prob(cutoff)}). "
            f"{playbook.action_summary}",
            icon=":material/verified:",
            title=f"{playbook.label} · {playbook.action_title}",
        )

    recommendations = generate_retention_recommendations(profile, risk_drivers)
    for rec in recommendations[:4]:
        st.markdown(f"- **{rec['strategy']}:** {rec['action']}")


def render_retention_triage_page() -> None:
    """Render the Customer triage view."""
    render_page_header(
        "Customer triage",
        "Search scored holdout accounts, inspect individual SHAP risk drivers, and test counterfactual retention levers.",
        right_slot=lambda: render_copilot_header_controls("Customer triage"),
    )

    try:
        cohort_df, X_test, _, cutoff = load_scored_holdout_cohort()
        bundle = load_model_bundle()
        explainer = load_shap_explainer()
    except (ModelArtifactLoadError, OSError, ValueError) as exc:
        logger.error("Failed loading Customer triage assets: %s", exc, exc_info=True)
        render_missing_model_error(str(exc))
        return

    if cohort_df.empty or X_test.empty:
        render_missing_model_error("Scored holdout cohort is empty.")
        return

    # ── Section 1: Select an account ──
    with st.container(border=True):
        st.subheader("1. Select an account")
        st.caption(
            f"Showing scored holdout accounts ({format_count(len(cohort_df))} total), sorted by predicted Churn risk."
        )

        f_col1, f_col2, f_col3 = st.columns([1.2, 1.0, 1.3], gap="medium")
        with f_col1:
            search_query = st.text_input(
                "Search Customer ID",
                placeholder="e.g. 4873-ILOLJ",
                key="triage_search",
            )
        with f_col2:
            selected_tiers = st.pills(
                "Operational Risk Tier",
                options=_DEFAULT_RISK_TIERS,
                selection_mode="multi",
                default=_DEFAULT_RISK_TIERS,
                key="triage_tiers",
                help="Operational Risk Tier: High (>= 50%), Medium (at or above the cost-optimal cutoff), or Low (below cutoff).",
            )
        with f_col3:
            selected_contract = (
                st.segmented_control(
                    "Contract",
                    options=_CONTRACT_FILTER_OPTIONS,
                    default="All",
                    key="triage_contract",
                )
                or "All"
            )

        filtered = filter_triage_cohort(
            cohort_df,
            search_query=search_query,
            risk_tiers=selected_tiers,
            contract=selected_contract,
        )

        if filtered.empty:
            st.info("No holdout accounts match the current filters.")
            st.button("Reset filters", on_click=_reset_triage_filters)
            return

        display_cols = [
            "customer_id",
            "risk_tier",
            "churn_prob",
            "contract",
            "tenure_months",
            "monthly_charges",
            "cltv",
            "internet_service",
        ]
        display_df = filtered[display_cols].copy()
        display_df["churn_prob"] = display_df["churn_prob"] * 100.0

        table_event = st.dataframe(
            display_df,
            hide_index=True,
            height=240,
            width="stretch",
            on_select="rerun",
            selection_mode="single-row",
            column_config={
                "customer_id": st.column_config.TextColumn("Customer ID"),
                "risk_tier": st.column_config.TextColumn(
                    "Operational Risk Tier",
                    help="Operational Risk Tier assigned from predicted Churn probability and cost-optimal cutoff.",
                ),
                "churn_prob": st.column_config.ProgressColumn(
                    "Churn risk",
                    format="%.1f%%",
                    min_value=0.0,
                    max_value=100.0,
                ),
                "contract": st.column_config.TextColumn("Contract"),
                "tenure_months": st.column_config.NumberColumn("Tenure (mo)", format="%d"),
                "monthly_charges": st.column_config.NumberColumn("Monthly ($)", format="$%.2f"),
                "cltv": st.column_config.NumberColumn(
                    "Lifetime value",
                    format="$%,.0f",
                    help="Customer Lifetime Value (CLTV): estimated total value over the customer relationship.",
                ),
                "internet_service": st.column_config.TextColumn("Internet"),
            },
            alt=(
                f"Searchable holdout customer triage queue showing {format_count(len(filtered))} "
                f"matching accounts sorted by Churn risk."
            ),
        )

    selected_rows = table_event.selection.rows if table_event and table_event.selection else []
    selected_idx = selected_rows[0] if selected_rows and selected_rows[0] < len(filtered) else 0
    selected_row = filtered.iloc[selected_idx]
    customer_id = str(selected_row["customer_id"])
    churn_prob = float(selected_row["churn_prob"])
    risk_tier = str(selected_row["risk_tier"])
    playbook = get_risk_playbook(risk_tier)
    st.session_state["selected_customer_id"] = customer_id

    X_reset = X_test.reset_index(drop=True)
    pos = int(selected_row["pos"])
    row_encoded = X_reset.iloc[[pos]]
    profile = decode_encoded_row_to_profile(X_reset.iloc[pos])
    api_url = get_api_base_url()
    use_api = probe_api_connected(api_url)
    explanation = explain_customer_via_api_or_local(
        row_encoded,
        bundle=bundle,
        explainer=explainer,
        use_api=use_api,
        api_url=api_url,
    )

    # ── Section 2: Account dossier ──
    with st.container(border=True):
        with st.container(
            horizontal=True,
            horizontal_alignment="distribute",
            vertical_alignment="center",
        ):
            st.subheader(f"2. Account dossier · {customer_id}", width="content")
            st.badge(f"{playbook.label} · {format_prob(churn_prob)}", color=playbook.badge_color)

        st.caption(
            f"{profile['contract']} · {profile['internet_service']} · "
            f"{int(round(float(profile['tenure_months'])))} mo tenure · "
            f"{format_monthly_charge(profile['monthly_charges'])} · "
            f"CLTV {format_currency_whole(profile['cltv'])} · "
            f"{profile['payment_method']}"
        )
        st.divider()

        d_left, d_right = st.columns([1.15, 1.0], gap="large")
        with d_left:
            st.markdown("**What's pushing this customer to leave vs. stay**")
            st.caption(
                "Rose bars raise predicted Churn probability; emerald bars lower it "
                "(probability-space SHAP explanation)."
            )
            top_driver_note = (
                f"Top risk driver: {explanation.risk_drivers[0][0]} ({explanation.risk_drivers[0][1]:+.3f})."
                if explanation.risk_drivers
                else "No positive risk drivers."
            )
            st.plotly_chart(
                generate_attribution_bar_chart(
                    explanation.risk_drivers,
                    explanation.protective_factors,
                    top_n=6,
                ),
                width="stretch",
                alt=(
                    f"Horizontal probability-space SHAP attribution chart for customer {customer_id} "
                    f"with predicted Churn probability {format_prob(churn_prob)}. {top_driver_note}"
                ),
            )

        with d_right:
            st.markdown("**Recommended retention playbook**")
            _render_differentiated_playbook(risk_tier, profile, explanation.risk_drivers, cutoff)
            st.space("small")
            _render_what_if_simulator(
                customer_id,
                profile,
                explanation,
                bundle,
                explainer,
                use_api=use_api,
                api_url=api_url,
            )


if __name__ == "__main__":
    render_retention_triage_page()
