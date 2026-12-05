"""PROTOTYPE — Throwaway UI/IA Redesign Explorer for ChurnOps (Ticket #89).

Three structurally different variants of the ChurnOps dashboard (IA, navigation,
design system, and Customer Triage UX), switchable via `?variant=A|B|C` and the
floating bottom-center switcher bar.

Run:
    uv run streamlit run src/final_project/dashboard/prototype_redesign.py

THROWAWAY CODE: Do not import in production or merge to master as-is.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Ensure repository src directory is importable when invoked directly
SRC_DIR = str(Path(__file__).resolve().parent.parent.parent)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from final_project.dashboard.state import (
    compute_holdout_financial_impact,
    load_clean_dataset,
    load_drift_metrics,
    load_metadata,
    load_mlflow_runs,
    load_model_bundle,
    load_retraining_logs,
    split_model_holdout,
)
from final_project.domain.cost import CostMatrix
from final_project.domain.risk import HIGH_RISK_THRESHOLD, classify_risk
from final_project.explainability import explain_customer_instance
from final_project.serving.adapter import encode_raw_profile

VARIANTS: dict[str, dict[str, str]] = {
    "A": {
        "name": "3-Act Demo Deck",
        "nav": "Top bar · 3 consolidated views",
        "triage": "Queue-first table → detail panel",
        "theme": "Native Streamlit 1.66, zero sidebar clutter",
    },
    "B": {
        "name": "4-Room Ops Console",
        "nav": "Lean sidebar · 4 focused pages",
        "triage": "Split-pane workbench (queue + tabbed inspector)",
        "theme": "Dense operational console, native progress bars",
    },
    "C": {
        "name": "Guided 5-Page Narrative",
        "nav": "Grouped sidebar · 5 pages (2 sections)",
        "triage": "Spotlight search + 6-lever live simulator",
        "theme": "Editorial hierarchy, KPI sparklines",
    },
}

VARIANT_KEYS = list(VARIANTS.keys())

TIER_BADGE_COLOR = {"High": "red", "Medium": "orange", "Low": "green"}
TIER_HEX = {"High": "#E11D48", "Medium": "#F59E0B", "Low": "#10B981"}


# ---------------------------------------------------------------------------
# Cached real data loaders (shared across all 3 variants)
# ---------------------------------------------------------------------------


def _decode_row_to_profile(row: pd.Series) -> dict[str, Any]:
    """Convert an encoded 27-feature row into a human-readable raw profile dict."""
    if row.get("Contract_Two year", 0) == 1:
        contract = "Two year"
    elif row.get("Contract_One year", 0) == 1:
        contract = "One year"
    else:
        contract = "Month-to-month"

    if row.get("Internet Service_Fiber optic", 0) == 1:
        internet = "Fiber optic"
    elif row.get("Internet Service_DSL", 0) == 1:
        internet = "DSL"
    else:
        internet = "No"

    if row.get("Payment Method_Electronic check", 0) == 1:
        payment = "Electronic check"
    elif row.get("Payment Method_Mailed check", 0) == 1:
        payment = "Mailed check"
    elif row.get("Payment Method_Bank transfer (automatic)", 0) == 1:
        payment = "Bank transfer (automatic)"
    else:
        payment = "Credit card (automatic)"

    yn = lambda col: "Yes" if row.get(col, 0) == 1 else "No"  # noqa: E731
    return {
        "gender": "Male" if row.get("Gender", 0) == 1 else "Female",
        "senior_citizen": yn("Senior Citizen"),
        "partner": yn("Partner"),
        "dependents": yn("Dependents"),
        "tenure_months": float(row.get("Tenure Months", 1.0)),
        "phone_service": yn("Phone Service"),
        "multiple_lines": yn("Multiple Lines"),
        "internet_service": internet,
        "online_security": yn("Online Security"),
        "online_backup": yn("Online Backup"),
        "device_protection": yn("Device Protection"),
        "tech_support": yn("Tech Support"),
        "streaming_tv": yn("Streaming TV"),
        "streaming_movies": yn("Streaming Movies"),
        "contract": contract,
        "paperless_billing": yn("Paperless Billing"),
        "payment_method": payment,
        "monthly_charges": float(row.get("Monthly Charges", 0.0)),
        "total_charges": float(row.get("Total Charges", 0.0)),
        "cltv": float(row.get("CLTV", 3000.0)),
    }


@st.cache_data(show_spinner=False)
def load_scored_holdout_cohort() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, float]:
    """Load the real scored holdout cohort (N=1,409) with real IBM CustomerIDs."""
    X, y, _ = load_clean_dataset()
    meta = load_metadata()
    bundle = load_model_bundle()
    _, X_test, _, y_test = split_model_holdout(X, y, test_samples=meta.get("test_samples"))

    # Align real IBM CustomerID from raw Excel if present; fallback to HOLDOUT-XXXX
    raw_path = Path("data/raw/Telco_customer_churn.xlsx")
    customer_ids: list[str]
    if raw_path.exists():
        try:
            raw_ids = pd.read_excel(raw_path, usecols=["CustomerID"])["CustomerID"]
            customer_ids = [
                str(raw_ids.iloc[idx]) if idx < len(raw_ids) else f"HOLDOUT-{i:04d}"
                for i, idx in enumerate(X_test.index)
            ]
        except Exception:
            customer_ids = [f"HOLDOUT-{i:04d}" for i in range(len(X_test))]
    else:
        customer_ids = [f"HOLDOUT-{i:04d}" for i in range(len(X_test))]

    risk_pred = bundle.predict_risk(X_test)
    cutoff = float(risk_pred.threshold_applied)

    records: list[dict[str, Any]] = []
    for pos, (_, row) in enumerate(X_test.iterrows()):
        prof = _decode_row_to_profile(row)
        prob = float(risk_pred.probabilities[pos])
        tier = str(risk_pred.risk_tiers[pos])
        records.append(
            {
                "pos": pos,
                "customer_id": customer_ids[pos],
                "churn_prob": prob,
                "risk_tier": tier,
                "flagged": prob >= cutoff,
                "contract": prof["contract"],
                "internet_service": prof["internet_service"],
                "payment_method": prof["payment_method"],
                "tenure_months": int(prof["tenure_months"]),
                "monthly_charges": round(prof["monthly_charges"], 2),
                "annual_value": round(prof["monthly_charges"] * 12.0, 2),
                "cltv": round(prof["cltv"], 0),
                "tech_support": prof["tech_support"],
                "online_security": prof["online_security"],
                "actual_churn": int(y_test.iloc[pos]),
            }
        )

    cohort_df = pd.DataFrame(records).sort_values("churn_prob", ascending=False).reset_index(drop=True)
    return cohort_df, X_test.reset_index(drop=True), y_test.reset_index(drop=True), cutoff


@st.cache_data(show_spinner=False)
def get_customer_shap(pos: int) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """Compute signed SHAP parent-feature attributions for a holdout customer."""
    _, X_test, _, _ = load_scored_holdout_cohort()
    bundle = load_model_bundle()
    exp = explain_customer_instance(bundle.model, X_test.iloc[[pos]])
    return exp.risk_drivers, exp.protective_factors


def compute_grounded_roi(
    cohort_df: pd.DataFrame,
    capacity_pct: int,
    save_rate_pct: int,
    offer_cost: float,
    value_basis: str = "Annualized (Monthly × 12)",
    scale_full_base: bool = False,
) -> dict[str, float]:
    """Grounded holdout ROI math from Ticket #87: sum(p_i * save_rate * value_i)."""
    n_target = max(1, int(round(len(cohort_df) * (capacity_pct / 100.0))))
    targeted = cohort_df.nlargest(n_target, "churn_prob")
    val_col = "annual_value" if "Annualized" in value_basis else "cltv"
    save_rate = save_rate_pct / 100.0
    scale = 5.0 if scale_full_base else 1.0

    expected_saved_rev = float((targeted["churn_prob"] * save_rate * targeted[val_col]).sum()) * scale
    campaign_spend = float(n_target * offer_cost) * scale
    net_roi = expected_saved_rev - campaign_spend
    roi_multiple = (expected_saved_rev / campaign_spend) if campaign_spend > 0 else 0.0
    return {
        "targeted_accounts": int(n_target * scale),
        "expected_saved_rev": expected_saved_rev,
        "campaign_spend": campaign_spend,
        "net_roi": net_roi,
        "roi_multiple": roi_multiple,
    }


def make_shap_chart(
    risk_drivers: list[tuple[str, float]],
    protective_factors: list[tuple[str, float]],
    height: int = 310,
) -> go.Figure:
    """Clean horizontal SHAP bar chart with honest probability-space axis label (Ticket #86)."""
    factors = protective_factors[:5][::-1] + risk_drivers[:5]
    if not factors:
        factors = [("Model Prior", 0.0)]
    names = [f[0] for f in factors]
    vals = [f[1] for f in factors]
    colors = ["#E11D48" if v >= 0 else "#059669" for v in vals]

    fig = go.Figure(
        go.Bar(
            y=names,
            x=vals,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in vals],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=42, t=12, b=36),
        xaxis_title="SHAP probability impact (churn risk delta)",
        yaxis_title=None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(zeroline=True, zerolinewidth=1.5),
    )
    return fig


def make_drift_chart(drift_df: pd.DataFrame, height: int = 320) -> go.Figure:
    """Dual monitoring timeline preview chart."""
    fig = go.Figure()
    if drift_df.empty:
        return fig
    live_col = "retrain_model_auc_recent" if "retrain_model_auc_recent" in drift_df.columns else None
    ref_col = "never_retrain_auc_reference" if "never_retrain_auc_reference" in drift_df.columns else None
    if live_col:
        fig.add_trace(
            go.Scatter(
                x=drift_df["week"],
                y=drift_df[live_col],
                mode="lines+markers",
                name="Adaptive retrained (Live AUC)",
                line=dict(color="#0284C7", width=2.5),
            )
        )
    if ref_col:
        fig.add_trace(
            go.Scatter(
                x=drift_df["week"],
                y=drift_df[ref_col],
                mode="lines+markers",
                name="Never-retrain baseline",
                line=dict(color="#94A3B8", width=2, dash="dash"),
            )
        )
    fig.add_vline(x=5, line_dash="dot", line_color="#EF4444", annotation_text="Drift injected (W5)")
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=24, b=36),
        xaxis_title="Simulated week",
        yaxis_title="ROC-AUC",
        yaxis=dict(range=[0.65, 1.0]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def render_differentiated_playbook(risk_tier: str, profile: dict[str, Any], cutoff: float) -> None:
    """Grounded retention playbook matching Ticket #87 (Medium Amber vs High Crimson)."""
    cost = CostMatrix()
    if risk_tier == "High":
        st.error(
            f"Probability >= {HIGH_RISK_THRESHOLD:.0%} — assign a Retention Specialist call within 48h "
            f"(budget up to ${cost.cost_fp:.0f} incentive vs ${cost.cost_fn:.0f} expected churn loss).",
            icon=":material/support_agent:",
            title="High-risk playbook · Specialist outreach",
        )
    elif risk_tier == "Medium":
        st.warning(
            f"Probability between {cutoff:.0%} and {HIGH_RISK_THRESHOLD:.0%} — enroll in automated "
            "low-touch email/SMS nurture campaign (no specialist call required yet).",
            icon=":material/mark_email_unread:",
            title="Medium-risk playbook · Automated nurture",
        )
    else:
        st.success(
            f"Probability below cost-optimal cutoff ({cutoff:.0%}) — no intervention spend authorized.",
            icon=":material/verified:",
            title="Low-risk · Standard loyalty track",
        )

    actions: list[str] = []
    if profile["contract"] == "Month-to-month":
        actions.append("**Contract lock-in:** Offer 12-month commitment with 15% introductory credit.")
    if profile["payment_method"] == "Electronic check":
        actions.append("**Billing friction:** Migrate to AutoPay (ACH/card) with $25 statement credit.")
    if profile["tech_support"] == "No" or profile["online_security"] == "No":
        actions.append("**Value shield:** Bundle 6-month complimentary Tech Support + Online Security.")
    if profile["monthly_charges"] >= 85.0:
        actions.append("**Price relief:** Review Fiber tier pricing; apply 3-month $15/mo loyalty credit.")
    if not actions:
        actions.append("**Maintain:** Quarterly satisfaction check-in and tenure milestone perks.")

    for item in actions:
        st.markdown(f"- {item}")


def run_what_if_score(base_profile: dict[str, Any], overrides: dict[str, Any]) -> tuple[float, str]:
    """Re-score a customer profile with counterfactual overrides via the real ModelBundle."""
    updated = {**base_profile, **overrides}
    bundle = load_model_bundle()
    encoded = encode_raw_profile(updated)
    res = bundle.predict_risk(encoded)
    return float(res.probabilities[0]), str(res.risk_tiers[0])


# ---------------------------------------------------------------------------
# Shared Copilot Drawer Preview (Ticket #88)
# ---------------------------------------------------------------------------


@st.dialog(
    "Operations & Retention Copilot",
    width="medium",
    position="right",
    icon=":material/smart_toy:",
)
def open_copilot_drawer(page_context: str, active_customer_id: str | None = None) -> None:
    """Preview of the native right-side Copilot drawer decided in Ticket #88."""
    st.caption(f"Context: **{page_context}** · Provider: :green-badge[Gemini 2.5 Flash] · Read-only tools")

    starters = [
        "Top 5 high-risk accounts by CLTV",
        f"Explain why {active_customer_id or '3668-QPYBK'} is at risk",
        f"What if {active_customer_id or '3668-QPYBK'} switches to 1-yr contract?",
        "Summarize drift & retraining triggers",
    ]
    picked = st.pills("Suggested prompts", starters, key="proto_copilot_pills")

    if picked:
        with st.chat_message("user"):
            st.markdown(picked)
        with st.chat_message("assistant"):
            with st.status("Ran 2 read-only tools", state="complete", expanded=False):
                st.markdown("- `get_customer_risk_explanation(customer_id='...')` → `0.81` (`High`)")
                st.markdown("- `simulate_what_if(contract='One year')` → `0.39` (`-42.0pp`, `Medium`)")
            st.markdown(
                "Prototype preview of the grounded Copilot drawer from Ticket #88. "
                "In production this calls `POST /chat` (or `CopilotService.chat()`) with "
                "automatic fail-fast fallback `Gemini → OpenRouter → Groq`."
            )

    st.chat_input("Ask about holdout risk, SHAP drivers, what-if, or drift...", key="proto_copilot_input")


# ---------------------------------------------------------------------------
# Floating Bottom-Center Variant Switcher (UI Prototype Pattern)
# ---------------------------------------------------------------------------


def get_active_variant() -> str:
    raw = str(st.query_params.get("variant", "A")).upper()
    return raw if raw in VARIANTS else "A"


def render_floating_switcher(current: str, page_summary: str) -> None:
    """Fixed bottom-center pill switcher with ← / → arrows and keyboard support."""
    idx = VARIANT_KEYS.index(current)
    prev_k = VARIANT_KEYS[(idx - 1) % len(VARIANT_KEYS)]
    next_k = VARIANT_KEYS[(idx + 1) % len(VARIANT_KEYS)]
    meta = VARIANTS[current]

    # Prototype state strip at bottom of page (per prototype rule #5: Surface the state)
    st.space("small")
    st.caption(
        f"Prototype state · Variant **{current} ({meta['name']})** · "
        f"Nav: {meta['nav']} · Triage: {meta['triage']} · Active view: {page_summary}"
    )

    switcher_html = f"""
    <style>
      .proto-switcher-bar {{
        position: fixed;
        bottom: 16px;
        left: 50%;
        transform: translateX(-50%);
        z-index: 999999;
        display: inline-flex;
        align-items: center;
        gap: 12px;
        background: #0F172A;
        color: #F8FAFC;
        border: 1px solid #334155;
        border-radius: 9999px;
        padding: 6px 14px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
        font-family: Inter, -apple-system, sans-serif;
        font-size: 13px;
        white-space: nowrap;
      }}
      .proto-switcher-bar a {{
        color: #93C5FD;
        text-decoration: none;
        font-weight: 700;
        padding: 2px 8px;
        border-radius: 9999px;
        transition: background 0.15s ease;
      }}
      .proto-switcher-bar a:hover {{
        background: rgba(147, 197, 253, 0.16);
      }}
      .proto-switcher-pill {{
        background: #1D4ED8;
        color: #FFFFFF;
        font-weight: 700;
        font-size: 11px;
        padding: 2px 7px;
        border-radius: 9999px;
        letter-spacing: 0.04em;
      }}
      .proto-switcher-hint {{
        color: #94A3B8;
        font-size: 11px;
      }}
    </style>
    <div class="proto-switcher-bar" role="region" aria-label="Prototype variant switcher">
      <a id="proto-prev" href="?variant={prev_k}" target="_self" title="Previous variant (←)">←</a>
      <span class="proto-switcher-pill">PROTOTYPE</span>
      <strong>{current} · {meta['name']}</strong>
      <span class="proto-switcher-hint">(← / →)</span>
      <a id="proto-next" href="?variant={next_k}" target="_self" title="Next variant (→)">→</a>
    </div>
    <script>
      (function() {{
        const sharedPaths = new Set(["/", "/overview", "/triage"]);
        function buildUrl(v) {{
          const path = sharedPaths.has(window.location.pathname) ? window.location.pathname : "/";
          return path + "?variant=" + v;
        }}
        const prevEl = document.getElementById("proto-prev");
        const nextEl = document.getElementById("proto-next");
        if (prevEl) prevEl.href = buildUrl("{prev_k}");
        if (nextEl) nextEl.href = buildUrl("{next_k}");

        if (!window.__churnopsProtoKeysBound) {{
          window.__churnopsProtoKeysBound = true;
          document.addEventListener("keydown", function(e) {{
            const tag = (e.target && e.target.tagName) ? e.target.tagName.toUpperCase() : "";
            if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || (e.target && e.target.isContentEditable)) {{
              return;
            }}
            if (e.key === "ArrowLeft") {{
              const a = document.getElementById("proto-prev");
              if (a) window.location.assign(a.href);
            }} else if (e.key === "ArrowRight") {{
              const a = document.getElementById("proto-next");
              if (a) window.location.assign(a.href);
            }}
          }});
        }}
      }})();
    </script>
    """
    st.html(switcher_html, unsafe_allow_javascript=True)


# ===========================================================================
# VARIANT A — "3-Act Demo Deck" (Top Navigation · 3 Views · Queue-First Triage)
# ===========================================================================


def _variant_a_header(title: str, subtitle: str, page_context: str, customer_id: str | None = None) -> None:
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.title(title, width="content")
        if st.button(
            "Copilot",
            icon=":material/auto_awesome:",
            type="secondary",
            width="content",
            key=f"cop_a_{page_context}",
        ):
            open_copilot_drawer(page_context, customer_id)
    st.caption(subtitle)
    st.space("medium")


def variant_a_overview() -> None:
    cohort_df, X_test, y_test, cutoff = load_scored_holdout_cohort()
    bundle = load_model_bundle()
    meta = load_metadata()
    impact = compute_holdout_financial_impact(bundle, X_test, y_test)

    _variant_a_header(
        "Executive overview",
        f"Snapshot of {len(cohort_df):,} scored customer accounts — revenue at risk, campaign ROI, and where churn concentrates.",
        "Executive & ROI",
    )

    # ── Section 1: Headline KPIs ──
    high_n = int((cohort_df["risk_tier"] == "High").sum())
    med_n = int((cohort_df["risk_tier"] == "Medium").sum())
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    k1.metric(
        "Projected cost savings",
        f"${impact['net_savings']:,.0f}",
        f"-{impact['pct_reduction']:.0f}% vs standard rules",
        border=True,
        help="Savings from using our cost-optimal 10% alert threshold ($200 lost customer vs $20 retention offer) instead of a default 50% cutoff.",
    )
    k2.metric(
        "High-risk accounts",
        f"{high_n:,}",
        f"{high_n / len(cohort_df):.0%} specialist outreach",
        border=True,
        help="Customers with ≥50% predicted churn risk. Recommended for direct retention specialist calls.",
    )
    k3.metric(
        "Medium-risk accounts",
        f"{med_n:,}",
        f"{med_n / len(cohort_df):.0%} automated nurture",
        border=True,
        help="Customers between 10% and 50% churn risk. Recommended for low-cost automated email/SMS retention offers.",
    )
    k4.metric(
        "Model accuracy (ROC-AUC)",
        f"{meta.get('holdout_roc_auc', 0.84):.2f}",
        "1.00 = perfect ranking",
        border=True,
        help="Measures how reliably the model ranks likely churners above loyal customers on unseen holdout data.",
    )

    st.space("medium")

    # ── Section 2: Primary 2-Column Workspace (ROI Simulator + Risk Concentration) ──
    roi_col, chart_col = st.columns([1.15, 1], gap="large")

    with roi_col:
        with st.container(border=True, height="stretch"):
            h_left, h_right = st.columns([3, 1.3], vertical_alignment="center")
            h_left.subheader("Retention ROI calculator")
            with h_right:
                with st.popover("Assumptions", icon=":material/tune:", width="stretch"):
                    basis = st.segmented_control(
                        "Customer value metric",
                        ["Annual revenue", "Lifetime value (CLTV)"],
                        default="Annual revenue",
                        key="a_basis",
                        help="Annual revenue = 12 × monthly bill. CLTV = estimated total value of a customer over their full lifetime.",
                    ) or "Annual revenue"
                    scale_full = st.toggle(
                        "Scale ×5 to full 7,043 base",
                        value=False,
                        key="a_scale",
                        help="Holdout sample is 20% of the portfolio (1,409 accounts). Toggle to project across all 7,043 accounts.",
                    )
                    st.caption(
                        "**Formula:** `Σ(churn probability × success rate × customer value) − $20 × contacted`"
                    )

            st.caption("Choose how many top-risk customers to contact and your expected offer success rate.")
            s1, s2 = st.columns(2, gap="medium")
            cap = s1.slider(
                "Customers contacted (top %)",
                5,
                50,
                20,
                step=5,
                key="a_cap",
                help="Contacts the highest-risk customers first so budget goes to accounts most likely to leave.",
            )
            save_r = s2.slider(
                "Offer success rate (%)",
                10,
                60,
                25,
                step=5,
                key="a_save",
                help="Share of contacted churning customers who accept the offer and stay.",
            )

            roi = compute_grounded_roi(
                cohort_df,
                cap,
                save_r,
                CostMatrix().cost_fp,
                "Annualized" if basis == "Annual revenue" else "CLTV",
                scale_full,
            )

            st.divider()
            st.metric(
                "Estimated net campaign profit",
                f"${roi['net_roi']:,.0f}",
                f"{roi['roi_multiple']:.1f}× return on ${roi['campaign_spend']:,.0f} spend",
            )
            m1, m2, m3 = st.columns(3)
            m1.metric("Contacted", f"{roi['targeted_accounts']:,}")
            m2.metric("Expected saved", f"${roi['expected_saved_rev']:,.0f}")
            m3.metric("Offer budget", f"${roi['campaign_spend']:,.0f}")

    with chart_col:
        with st.container(border=True, height="stretch"):
            mtm_high = int(((cohort_df["contract"] == "Month-to-month") & (cohort_df["risk_tier"] == "High")).sum())
            mtm_share = (mtm_high / high_n * 100) if high_n > 0 else 0.0
            st.subheader("Where churn risk concentrates")
            st.caption(
                f"Month-to-month plans represent **{mtm_share:.0f}%** of all High-Risk accounts — "
                "contract upgrades are the strongest retention lever."
            )
            seg = cohort_df.groupby(["contract", "risk_tier"]).size().unstack(fill_value=0)
            ordered_cols = [c for c in ["High", "Medium", "Low"] if c in seg.columns]
            fig = go.Figure()
            for tier_name in ordered_cols:
                fig.add_trace(
                    go.Bar(
                        name=f"{tier_name} risk",
                        x=seg.index.tolist(),
                        y=seg[tier_name].tolist(),
                        marker_color=TIER_HEX[tier_name],
                    )
                )
            fig.update_layout(
                barmode="stack",
                height=310,
                margin=dict(l=8, r=8, t=24, b=36),
                xaxis_title="Contract type",
                yaxis_title="Customers",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, width="stretch", alt="Stacked bar chart of High, Medium, and Low risk customers by contract type")

    render_floating_switcher("A", "Executive overview")


def variant_a_triage() -> None:
    cohort_df, X_test, _, cutoff = load_scored_holdout_cohort()

    _variant_a_header(
        "Customer triage",
        f"Search and prioritize {len(cohort_df):,} scored holdout accounts, then inspect risk drivers and retention playbooks below.",
        "Customer Triage",
    )

    # ── Section 1: Account Queue ──
    with st.container(border=True):
        st.subheader("1. Select an account")
        f1, f2, f3 = st.columns([1.4, 1.3, 1.3], gap="medium", vertical_alignment="bottom")
        search_q = f1.text_input("Search Customer ID", placeholder="e.g. 3668-QPYBK", key="a_search")
        tier_filter = f2.pills("Risk tier", ["High", "Medium", "Low"], selection_mode="multi", default=["High", "Medium"], key="a_tiers")
        contract_filter = f3.segmented_control("Contract", ["All", "Month-to-month", "One year", "Two year"], default="All", key="a_contract") or "All"

        filtered = cohort_df.copy()
        if tier_filter:
            filtered = filtered[filtered["risk_tier"].isin(tier_filter)]
        if contract_filter != "All":
            filtered = filtered[filtered["contract"] == contract_filter]
        if search_q.strip():
            filtered = filtered[filtered["customer_id"].str.contains(search_q.strip(), case=False, na=False)]

        display_cols = ["customer_id", "risk_tier", "churn_prob", "contract", "tenure_months", "monthly_charges", "cltv", "internet_service"]
        event = st.dataframe(
            filtered[display_cols],
            hide_index=True,
            height=220,
            on_select="rerun",
            selection_mode="single-row",
            column_config={
                "customer_id": st.column_config.TextColumn("Customer ID"),
                "risk_tier": st.column_config.TextColumn("Tier"),
                "churn_prob": st.column_config.ProgressColumn("Churn risk", format="%.1f%%", min_value=0.0, max_value=1.0),
                "contract": st.column_config.TextColumn("Contract"),
                "tenure_months": st.column_config.NumberColumn("Tenure (mo)"),
                "monthly_charges": st.column_config.NumberColumn("Monthly ($)", format="$%.2f"),
                "cltv": st.column_config.NumberColumn(
                    "Lifetime value",
                    format="$%,.0f",
                    help="Customer Lifetime Value (CLTV): estimated total value of this customer over their relationship.",
                ),
                "internet_service": st.column_config.TextColumn("Internet"),
            },
            alt="Searchable holdout customer triage queue",
        )

    selected_row = filtered.iloc[event.selection.rows[0]] if (event.selection.rows and not filtered.empty) else (filtered.iloc[0] if not filtered.empty else cohort_df.iloc[0])
    pos = int(selected_row["pos"])
    profile = _decode_row_to_profile(X_test.iloc[pos])
    risk_drivers, protective = get_customer_shap(pos)
    tier = str(selected_row["risk_tier"])

    st.space("medium")

    # ── Section 2: Selected Account Dossier ──
    with st.container(border=True):
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.subheader(f"2. Account dossier · {selected_row['customer_id']}", width="content")
            st.badge(f"{tier} risk · {selected_row['churn_prob']:.1%}", color=TIER_BADGE_COLOR[tier])
        st.caption(
            f"{profile['contract']} · {profile['internet_service']} · "
            f"{int(profile['tenure_months'])} mo tenure · ${profile['monthly_charges']:.2f}/mo · Lifetime value ${profile['cltv']:,.0f}"
        )
        st.divider()

        d_left, d_right = st.columns([1.2, 1], gap="large")
        with d_left:
            st.markdown("**What's pushing this customer to leave vs. stay**")
            st.caption("Red bars increase churn risk; green bars help keep the customer retained (SHAP explanation).")
            st.plotly_chart(
                make_shap_chart(risk_drivers, protective, height=290),
                width="stretch",
                alt=f"SHAP risk and protective factors for {selected_row['customer_id']}",
            )

        with d_right:
            st.markdown("**Recommended retention playbook**")
            render_differentiated_playbook(tier, profile, cutoff)
            st.space("small")
            with st.expander("Test counterfactual what-if levers", icon=":material/tune:"):
                w_contract = st.segmented_control("Contract", ["Month-to-month", "One year", "Two year"], default=profile["contract"], key=f"a_wc_{pos}") or profile["contract"]
                w_support = st.toggle("Add Tech Support", value=(profile["tech_support"] == "Yes"), key=f"a_ws_{pos}")
                w_charge = st.slider("Monthly charges ($)", 20.0, 125.0, float(profile["monthly_charges"]), 2.5, key=f"a_wchg_{pos}")
                new_p, new_tier = run_what_if_score(
                    profile,
                    {"contract": w_contract, "tech_support": "Yes" if w_support else "No", "monthly_charges": w_charge},
                )
                delta_pp = (new_p - float(selected_row["churn_prob"])) * 100
                st.metric("Simulated churn risk", f"{new_p:.1%}", f"{delta_pp:+.1f} pp ({new_tier})", delta_color="inverse")

    render_floating_switcher("A", f"Customer Triage · {selected_row['customer_id']}")


def variant_a_ops() -> None:
    drift_df = load_drift_metrics()
    meta = load_metadata()
    logs = load_retraining_logs()
    runs_df = load_mlflow_runs()

    _variant_a_header(
        "Model, drift & retraining ops",
        "ADR 0001 dual monitoring, production champion diagnostics, and MLflow experiment history.",
        "Model & Drift Ops",
    )

    section = st.segmented_control(
        "Operations view",
        ["Drift & retraining", "Model benchmark", "MLflow experiments"],
        default="Drift & retraining",
        label_visibility="collapsed",
        key="a_ops_seg",
    ) or "Drift & retraining"

    st.space("small")
    if section == "Drift & retraining":
        st.subheader("Dual monitoring timeline (8-week simulation)")
        st.plotly_chart(make_drift_chart(drift_df, height=340), width="stretch", alt="Weekly Live AUC vs never-retrain baseline")
        st.caption(f"Retraining trigger weeks recorded: {sorted(logs.keys()) if logs else 'None'}")
    elif section == "Model benchmark":
        st.subheader("Production champion summary")
        with st.container(horizontal=True):
            st.metric("Algorithm", str(meta.get("algorithm", "Unknown")), border=True)
            st.metric("Holdout AUC", f"{meta.get('holdout_roc_auc', 0.0):.4f}", border=True)
            st.metric("CV AUC", f"{meta.get('cv_auc_mean', 0.0):.4f}", border=True)
            st.metric("Decision cutoff τ", f"{meta.get('optimal_threshold', 0.10):.2f}", border=True)
    else:
        st.subheader("MLflow trial audit")
        if runs_df.empty:
            st.info("No local MLflow runs found in `mlflow.db`. Run `uv run churn tune` to populate trial history.", icon=":material/info:")
        else:
            st.dataframe(runs_df.head(15), hide_index=True, alt="MLflow optimization runs")

    render_floating_switcher("A", f"Model & Drift Ops · {section}")


# ===========================================================================
# VARIANT B — "4-Room Ops Console" (Lean Sidebar · 4 Pages · Split Workbench)
# ===========================================================================


def _variant_b_sidebar() -> None:
    meta = load_metadata()
    with st.sidebar:
        st.markdown("### :material/bolt: ChurnOps")
        st.caption("Operations Console · Variant B")
        if st.button("Ask Copilot", icon=":material/smart_toy:", type="primary", width="stretch", key="cop_b_sidebar"):
            open_copilot_drawer("Ops Console")
        with st.container(border=True):
            st.caption("ACTIVE CHAMPION")
            st.markdown(f"**{meta.get('algorithm', 'Model')}**")
            st.markdown(f":green-badge[AUC {meta.get('holdout_roc_auc', 0.84):.3f}] :blue-badge[τ {meta.get('optimal_threshold', 0.10):.2f}]")


def variant_b_overview() -> None:
    cohort_df, X_test, y_test, cutoff = load_scored_holdout_cohort()
    bundle = load_model_bundle()
    impact = compute_holdout_financial_impact(bundle, X_test, y_test)

    st.title("Portfolio overview")
    st.caption(f"Scored holdout cohort (N = {len(cohort_df):,}) · Cost matrix $200 FN / $20 FP · Optimal cutoff τ = {cutoff:.2f}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Net loss saved", f"${impact['net_savings']:,.0f}", f"-{impact['pct_reduction']:.1f}%", border=True)
    c2.metric("High risk (≥50%)", f"{int((cohort_df['risk_tier'] == 'High').sum()):,}", "Specialist call", border=True)
    c3.metric("Medium risk (10–50%)", f"{int((cohort_df['risk_tier'] == 'Medium').sum()):,}", "Automated nurture", border=True)
    c4.metric("Low risk (<10%)", f"{int((cohort_df['risk_tier'] == 'Low').sum()):,}", "No spend", border=True)

    left, right = st.columns([1.2, 1])
    with left:
        with st.container(border=True):
            st.subheader("Retention ROI calculator")
            cap = st.slider("Campaign capacity (% of cohort)", 5, 50, 15, 5, key="b_cap")
            save_r = st.slider("Save rate (%)", 10, 60, 25, 5, key="b_save")
            roi = compute_grounded_roi(cohort_df, cap, save_r, CostMatrix().cost_fp)
            st.metric("Projected net ROI (holdout)", f"${roi['net_roi']:,.0f}", f"{roi['roi_multiple']:.1f}× on ${roi['campaign_spend']:,.0f} spend")
    with right:
        with st.container(border=True):
            st.subheader("Top exposed segments")
            seg = cohort_df.groupby("contract", as_index=False).agg(
                accounts=("customer_id", "count"),
                avg_risk=("churn_prob", "mean"),
                high_risk=("risk_tier", lambda s: int((s == "High").sum())),
            )
            st.dataframe(
                seg,
                hide_index=True,
                column_config={"avg_risk": st.column_config.ProgressColumn("Avg risk", format="%.1f%%", min_value=0.0, max_value=1.0)},
                alt="Segment risk summary by contract",
            )

    render_floating_switcher("B", "Portfolio overview")


def variant_b_triage() -> None:
    cohort_df, X_test, _, cutoff = load_scored_holdout_cohort()

    st.title("Customer triage workbench")
    st.caption("Split-pane operator console: filter & pick on the left, inspect SHAP / playbook / what-if on the right.")

    q_col, i_col = st.columns([1.05, 1.45], gap="medium")

    with q_col:
        with st.container(border=True):
            st.subheader("Account queue", icon=":material/list_alt:")
            search_q = st.text_input("Find Customer ID", placeholder="Search 1,409 holdout IDs...", label_visibility="collapsed", key="b_search")
            tier_sel = st.segmented_control("Tier", ["All", "High", "Medium", "Low"], default="High", label_visibility="collapsed", key="b_tier") or "All"
            sort_by = st.selectbox("Sort queue by", ["Highest churn risk", "Highest CLTV", "Highest monthly bill"], key="b_sort")

            q_df = cohort_df.copy()
            if tier_sel != "All":
                q_df = q_df[q_df["risk_tier"] == tier_sel]
            if search_q.strip():
                q_df = q_df[q_df["customer_id"].str.contains(search_q.strip(), case=False, na=False)]
            if sort_by == "Highest CLTV":
                q_df = q_df.sort_values("cltv", ascending=False)
            elif sort_by == "Highest monthly bill":
                q_df = q_df.sort_values("monthly_charges", ascending=False)

            ev = st.dataframe(
                q_df[["customer_id", "churn_prob", "cltv", "contract"]],
                hide_index=True,
                height=420,
                on_select="rerun",
                selection_mode="single-row",
                column_config={
                    "customer_id": st.column_config.TextColumn("ID", width="small"),
                    "churn_prob": st.column_config.ProgressColumn("Risk", format="%.0f%%", min_value=0.0, max_value=1.0, width="small"),
                    "cltv": st.column_config.NumberColumn("CLTV", format="$%,.0f", width="small"),
                    "contract": st.column_config.TextColumn("Contract", width="small"),
                },
                alt="Compact customer triage queue",
            )

    selected = q_df.iloc[ev.selection.rows[0]] if (ev.selection.rows and not q_df.empty) else (q_df.iloc[0] if not q_df.empty else cohort_df.iloc[0])
    pos = int(selected["pos"])
    profile = _decode_row_to_profile(X_test.iloc[pos])
    risk_drivers, protective = get_customer_shap(pos)

    with i_col:
        with st.container(border=True):
            top_l, top_r = st.columns([2.5, 1], vertical_alignment="center")
            with top_l:
                st.subheader(f"Account {selected['customer_id']}")
                st.caption(f"{profile['contract']} · {profile['internet_service']} · {int(profile['tenure_months'])} mo · ${profile['monthly_charges']:.2f}/mo")
            with top_r:
                tier = str(selected["risk_tier"])
                st.badge(f"{tier} · {selected['churn_prob']:.1%}", color=TIER_BADGE_COLOR[tier])

            st.progress(float(selected["churn_prob"]), text=f"Predicted churn risk: {selected['churn_prob']:.1%} (cutoff {cutoff:.0%})")

            tab_shap, tab_play, tab_whatif = st.tabs(["SHAP drivers", "Retention playbook", "What-If levers"])
            with tab_shap:
                st.plotly_chart(make_shap_chart(risk_drivers, protective, height=300), width="stretch", alt="SHAP drivers")
            with tab_play:
                render_differentiated_playbook(tier, profile, cutoff)
            with tab_whatif:
                st.caption("Adjust only the 5 actionable levers instead of 19 raw dropdowns:")
                l1, l2 = st.columns(2)
                w_contract = l1.selectbox("Contract", ["Month-to-month", "One year", "Two year"], index=["Month-to-month", "One year", "Two year"].index(profile["contract"]), key=f"b_wc_{pos}")
                w_payment = l2.selectbox("Payment", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], index=["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"].index(profile["payment_method"]), key=f"b_wp_{pos}")
                l3, l4, l5 = st.columns(3)
                w_tech = l3.toggle("Tech Support", value=(profile["tech_support"] == "Yes"), key=f"b_wt_{pos}")
                w_sec = l4.toggle("Online Security", value=(profile["online_security"] == "Yes"), key=f"b_ws_{pos}")
                w_chg = l5.number_input("Monthly ($)", 18.0, 140.0, float(profile["monthly_charges"]), 2.5, key=f"b_wchg_{pos}")

                sim_p, sim_tier = run_what_if_score(
                    profile,
                    {
                        "contract": w_contract,
                        "payment_method": w_payment,
                        "tech_support": "Yes" if w_tech else "No",
                        "online_security": "Yes" if w_sec else "No",
                        "monthly_charges": w_chg,
                    },
                )
                st.metric("Counterfactual risk", f"{sim_p:.1%}", f"{(sim_p - float(selected['churn_prob'])) * 100:+.1f} pp → {sim_tier}", delta_color="inverse", border=True)

    render_floating_switcher("B", f"Customer triage · {selected['customer_id']}")


def variant_b_drift() -> None:
    drift_df = load_drift_metrics()
    st.title("Drift & retraining monitor")
    st.caption("Dedicated ADR 0001 Dual Monitoring view: unsupervised PSI early warning + delayed prequential Live AUC.")
    with st.container(border=True):
        st.plotly_chart(make_drift_chart(drift_df, height=340), width="stretch", alt="Drift and retraining timeline")
    render_floating_switcher("B", "Drift & retraining")


def variant_b_models() -> None:
    meta = load_metadata()
    runs_df = load_mlflow_runs()
    st.title("Model diagnostics & experiments")
    st.caption("Consolidates candidate model benchmark, calibration, and MLflow trials into one engineering page.")
    with st.container(horizontal=True):
        st.metric("Champion", str(meta.get("algorithm", "Model")), border=True)
        st.metric("Holdout ROC-AUC", f"{meta.get('holdout_roc_auc', 0.84):.4f}", border=True)
        st.metric("MLflow runs", f"{len(runs_df)}", border=True)
    render_floating_switcher("B", "Model & experiments")


# ===========================================================================
# VARIANT C — "Guided 5-Page Narrative" (Grouped 5-Page Sidebar · Spotlight Triage)
# ===========================================================================


def _variant_c_sidebar() -> None:
    meta = load_metadata()
    with st.sidebar:
        st.markdown("### :material/analytics: ChurnOps")
        st.caption("Guided 5-Page Narrative · Variant C")
        if st.button("Open Copilot", icon=":material/smart_toy:", type="primary", width="stretch", key="cop_c_sidebar"):
            open_copilot_drawer("ChurnOps")
        st.caption(f"Champion: `{meta.get('algorithm', 'Model')}` · Cutoff: `{meta.get('optimal_threshold', 0.10):.2f}`")


def variant_c_overview() -> None:
    cohort_df, X_test, y_test, cutoff = load_scored_holdout_cohort()
    drift_df = load_drift_metrics()
    bundle = load_model_bundle()
    impact = compute_holdout_financial_impact(bundle, X_test, y_test)
    auc_spark = (
        drift_df["retrain_model_auc_recent"].dropna().tolist()
        if (not drift_df.empty and "retrain_model_auc_recent" in drift_df.columns)
        else [0.84, 0.85, 0.84]
    )

    st.title("Executive overview")
    st.caption("All 5 pages preserved, grouped into Business & Operations vs MLOps & Governance, using native Streamlit 1.66 sparkline metrics.")

    with st.container(horizontal=True):
        st.metric("Holdout AUC trend", f"{bundle.metadata.holdout_roc_auc:.4f}", "+0.02 post-retrain", border=True, chart_data=auc_spark, chart_type="line")
        st.metric("Cost-optimal savings", f"${impact['net_savings']:,.0f}", f"-{impact['pct_reduction']:.1f}% loss", border=True)
        st.metric("Flagged cohort (≥10%)", f"{int(cohort_df['flagged'].sum()):,}", f"{cohort_df['flagged'].mean():.1%} of holdout", border=True)

    render_floating_switcher("C", "Executive overview")


def variant_c_triage() -> None:
    cohort_df, X_test, _, cutoff = load_scored_holdout_cohort()

    st.title("Customer retention triage")
    st.caption("Spotlight search across all 1,409 real holdout accounts + 6-lever live intervention simulator.")

    # Quick real-customer spotlights
    high_sample = cohort_df[cohort_df["risk_tier"] == "High"].iloc[0]
    med_sample = cohort_df[cohort_df["risk_tier"] == "Medium"].iloc[0]
    low_sample = cohort_df[cohort_df["risk_tier"] == "Low"].iloc[0]

    spotlight_map = {
        f"High risk · {high_sample['customer_id']} ({high_sample['churn_prob']:.0%})": int(high_sample["pos"]),
        f"Medium nurture · {med_sample['customer_id']} ({med_sample['churn_prob']:.0%})": int(med_sample["pos"]),
        f"Loyal benchmark · {low_sample['customer_id']} ({low_sample['churn_prob']:.0%})": int(low_sample["pos"]),
    }

    s1, s2 = st.columns([1.3, 1.7], vertical_alignment="bottom")
    picked_spot = s1.pills("Real spotlight accounts", list(spotlight_map.keys()), key="c_spot")

    # Searchable selectbox across all 1,409 holdout accounts
    labels = [
        f"{r.customer_id} — {r.churn_prob:.0%} ({r.risk_tier}) · {r.contract} · ${r.monthly_charges:.0f}/mo"
        for r in cohort_df.itertuples(index=False)
    ]
    default_idx = 0
    if picked_spot:
        target_pos = spotlight_map[picked_spot]
        match_idx = cohort_df.index[cohort_df["pos"] == target_pos].tolist()
        if match_idx:
            default_idx = int(match_idx[0])

    selected_label = s2.selectbox("Or search any holdout account (1,409)", labels, index=default_idx, key="c_select")
    sel_row = cohort_df.iloc[labels.index(selected_label)]
    pos = int(sel_row["pos"])
    profile = _decode_row_to_profile(X_test.iloc[pos])
    risk_drivers, protective = get_customer_shap(pos)

    # Full-width horizontal decision strip (replaces giant speedometer gauge)
    with st.container(border=True):
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Churn probability", f"{sel_row['churn_prob']:.1%}")
        m2.metric("Risk tier", str(sel_row["risk_tier"]))
        m3.metric("Contract", profile["contract"])
        m4.metric("Monthly bill", f"${profile['monthly_charges']:.2f}")
        m5.metric("CLTV", f"${profile['cltv']:,.0f}")

    left, right = st.columns([1.2, 1])
    with left:
        with st.container(border=True):
            st.subheader("Why this customer is at risk (SHAP)")
            st.plotly_chart(make_shap_chart(risk_drivers, protective, height=300), width="stretch", alt="SHAP attribution chart")
        with st.container(border=True):
            st.subheader("Grounded retention playbook")
            render_differentiated_playbook(str(sel_row["risk_tier"]), profile, cutoff)

    with right:
        with st.container(border=True):
            st.subheader("6-lever intervention simulator")
            st.caption("Test retention offers live and see the probability delta immediately.")
            w_contract = st.segmented_control("Contract", ["Month-to-month", "One year", "Two year"], default=profile["contract"], key=f"c_wc_{pos}") or profile["contract"]
            w_payment = st.selectbox("Payment method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], index=["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"].index(profile["payment_method"]), key=f"c_wp_{pos}")
            w_chg = st.slider("Monthly charges ($)", 18.0, 140.0, float(profile["monthly_charges"]), 2.5, key=f"c_wchg_{pos}")
            t1, t2, t3 = st.columns(3)
            w_tech = t1.toggle("Tech Support", value=(profile["tech_support"] == "Yes"), key=f"c_wt_{pos}")
            w_sec = t2.toggle("Online Security", value=(profile["online_security"] == "Yes"), key=f"c_ws_{pos}")
            w_paper = t3.toggle("Paperless", value=(profile["paperless_billing"] == "Yes"), key=f"c_wpp_{pos}")

            sim_p, sim_tier = run_what_if_score(
                profile,
                {
                    "contract": w_contract,
                    "payment_method": w_payment,
                    "monthly_charges": w_chg,
                    "tech_support": "Yes" if w_tech else "No",
                    "online_security": "Yes" if w_sec else "No",
                    "paperless_billing": "Yes" if w_paper else "No",
                },
            )
            delta_pp = (sim_p - float(sel_row["churn_prob"])) * 100
            st.metric("Post-intervention risk", f"{sim_p:.1%}", f"{delta_pp:+.1f} pp ({sim_tier} tier)", delta_color="inverse", border=True)

            with st.expander("All 20 profile attributes (read-only)"):
                st.json(profile)

    render_floating_switcher("C", f"Customer retention triage · {sel_row['customer_id']}")


def variant_c_drift() -> None:
    drift_df = load_drift_metrics()
    st.title("Drift & retraining monitor")
    st.plotly_chart(make_drift_chart(drift_df), width="stretch", alt="Drift monitoring chart")
    render_floating_switcher("C", "Drift & retraining monitor")


def variant_c_diagnostics() -> None:
    meta = load_metadata()
    st.title("Model diagnostics")
    with st.container(horizontal=True):
        st.metric("Champion", str(meta.get("algorithm", "Model")), border=True)
        st.metric("Holdout ROC-AUC", f"{meta.get('holdout_roc_auc', 0.84):.4f}", border=True)
        st.metric("Optimal cutoff", f"{meta.get('optimal_threshold', 0.10):.2f}", border=True)
    render_floating_switcher("C", "Model diagnostics")


def variant_c_experiments() -> None:
    runs_df = load_mlflow_runs()
    st.title("MLflow experiment hub")
    if runs_df.empty:
        st.info("No local MLflow runs found in `mlflow.db`.", icon=":material/info:")
    else:
        st.dataframe(runs_df.head(15), hide_index=True, alt="MLflow runs")
    render_floating_switcher("C", "MLflow experiment hub")


# ===========================================================================
# Entrypoint Router
# ===========================================================================


def main() -> None:
    st.set_page_config(
        page_title="ChurnOps Redesign Prototype (Ticket #89)",
        page_icon=":material/bolt:",
        layout="wide",
        initial_sidebar_state="auto",
    )

    variant = get_active_variant()

    if variant == "A":
        pg = st.navigation(
            [
                st.Page(variant_a_overview, title="Executive & ROI", icon=":material/dashboard:", url_path="overview", default=True),
                st.Page(variant_a_triage, title="Customer Triage", icon=":material/person_search:", url_path="triage"),
                st.Page(variant_a_ops, title="Model & Drift Ops", icon=":material/monitoring:", url_path="ops"),
            ],
            position="top",
        )
    elif variant == "B":
        _variant_b_sidebar()
        pg = st.navigation(
            [
                st.Page(variant_b_overview, title="Portfolio overview", icon=":material/dashboard:", url_path="overview", default=True),
                st.Page(variant_b_triage, title="Customer triage", icon=":material/person_search:", url_path="triage"),
                st.Page(variant_b_drift, title="Drift & retraining", icon=":material/monitoring:", url_path="drift"),
                st.Page(variant_b_models, title="Model & experiments", icon=":material/model_training:", url_path="models"),
            ],
            position="sidebar",
        )
    else:
        _variant_c_sidebar()
        pg = st.navigation(
            {
                "Business & operations": [
                    st.Page(variant_c_overview, title="Executive overview", icon=":material/dashboard:", url_path="overview", default=True),
                    st.Page(variant_c_triage, title="Customer triage", icon=":material/person_search:", url_path="triage"),
                ],
                "MLOps & governance": [
                    st.Page(variant_c_drift, title="Drift & retraining", icon=":material/monitoring:", url_path="drift"),
                    st.Page(variant_c_diagnostics, title="Model diagnostics", icon=":material/analytics:", url_path="diagnostics"),
                    st.Page(variant_c_experiments, title="Experiment hub", icon=":material/science:", url_path="experiments"),
                ],
            },
            position="sidebar",
        )

    pg.run()


if __name__ == "__main__":
    main()
