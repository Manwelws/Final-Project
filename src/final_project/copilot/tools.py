"""Read-only tool registry, schema adapters, and CopilotToolbox for the Operations & Retention Copilot."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal

from google.genai import types
import pandas as pd

from final_project.analytics import (
    CONTRACT_OPTIONS,
    PAYMENT_METHOD_OPTIONS,
    YES_NO_OPTIONS,
    compute_grounded_holdout_roi,
    compute_holdout_financial_impact,
    decode_encoded_row_to_profile,
    evaluate_what_if_scenario,
)
from final_project.copilot.schemas import (
    StructuredPayload,
    StructuredShapDrivers,
    StructuredTable,
    StructuredWhatIfDelta,
)
from final_project.domain.cost import CostMatrix
from final_project.domain.risk import get_risk_playbook
from final_project.explainability import explain_customer_instance
from final_project.registry import ModelBundle


@dataclass(frozen=True)
class ToolDefinition:
    """Single-source-of-truth JSON Schema definition for a read-only copilot tool."""

    name: str
    description: str
    parameters: dict[str, Any]


TOOL_DEFINITIONS: tuple[ToolDefinition, ...] = (
    ToolDefinition(
        name="get_portfolio_summary",
        description=(
            "Return grounded holdout portfolio churn risk tier distribution, Cost-Optimal Cutoff "
            "financial savings, and expected-value retention ROI for a targeting policy."
        ),
        parameters={
            "type": "object",
            "properties": {
                "targeting_mode": {
                    "type": "string",
                    "enum": ["high_only", "high_and_medium", "top_k"],
                    "description": "Which Operational Risk Tier slice to target.",
                },
                "top_k": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Number of highest-risk accounts when targeting_mode='top_k'.",
                },
                "save_rate": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.0,
                    "description": "Assumed retention save rate between 0.0 and 1.0 (default 0.35).",
                },
                "offer_cost": {
                    "type": "number",
                    "minimum": 0.0,
                    "description": "Per-customer retention outreach cost in USD (default 20.0).",
                },
                "value_basis": {
                    "type": "string",
                    "enum": ["annualized_revenue", "cltv"],
                    "description": "Customer value basis for protected revenue (default 'annualized_revenue').",
                },
                "scale_full_base": {
                    "type": "boolean",
                    "description": "If true, scale 20% holdout estimates by 5x to full customer base.",
                },
            },
            "additionalProperties": False,
        },
    ),
    ToolDefinition(
        name="list_high_risk_customers",
        description=(
            "List scored holdout customers ordered by descending churn probability, with optional "
            "filters on Operational Risk Tier, contract type, and minimum monthly charges."
        ),
        parameters={
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 25,
                    "description": "Maximum number of customers to return (clamped to 1..25, default 10).",
                },
                "risk_tier": {
                    "type": "string",
                    "enum": ["Low", "Medium", "High"],
                    "description": "Optional Operational Risk Tier filter.",
                },
                "contract": {
                    "type": "string",
                    "enum": list(CONTRACT_OPTIONS),
                    "description": "Optional contract type filter.",
                },
                "min_monthly_charges": {
                    "type": "number",
                    "minimum": 0.0,
                    "description": "Optional minimum monthly charges threshold in USD.",
                },
            },
            "additionalProperties": False,
        },
    ),
    ToolDefinition(
        name="lookup_customer",
        description=(
            "Look up a specific holdout customer by customer_id, returning their profile, "
            "predicted churn probability, Operational Risk Tier, and recommended retention playbook."
        ),
        parameters={
            "type": "object",
            "properties": {
                "customer_id": {
                    "type": "string",
                    "description": "Exact customer identifier (e.g. '7590-VHVEG' or 'HOLDOUT-0001').",
                },
            },
            "required": ["customer_id"],
            "additionalProperties": False,
        },
    ),
    ToolDefinition(
        name="explain_customer",
        description=(
            "Compute local parent-grouped SHAP risk drivers and protective factors explaining "
            "a specific holdout customer's churn probability."
        ),
        parameters={
            "type": "object",
            "properties": {
                "customer_id": {
                    "type": "string",
                    "description": "Exact customer identifier to explain.",
                },
                "top_n": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 15,
                    "description": "Maximum number of risk drivers and protective factors (default 5).",
                },
            },
            "required": ["customer_id"],
            "additionalProperties": False,
        },
    ),
    ToolDefinition(
        name="simulate_what_if",
        description=(
            "Run an ephemeral Counterfactual What-If Simulation for a customer across up to 5 "
            "retention levers without mutating any portfolio state."
        ),
        parameters={
            "type": "object",
            "properties": {
                "customer_id": {
                    "type": "string",
                    "description": "Exact customer identifier to simulate.",
                },
                "contract": {
                    "type": "string",
                    "enum": list(CONTRACT_OPTIONS),
                    "description": "Optional counterfactual contract term.",
                },
                "monthly_charges": {
                    "type": "number",
                    "exclusiveMinimum": 0.0,
                    "description": "Optional counterfactual monthly charges in USD (> 0).",
                },
                "tech_support": {
                    "type": "string",
                    "enum": list(YES_NO_OPTIONS),
                    "description": "Optional counterfactual Tech Support enrollment ('Yes' or 'No').",
                },
                "online_security": {
                    "type": "string",
                    "enum": list(YES_NO_OPTIONS),
                    "description": "Optional counterfactual Online Security enrollment ('Yes' or 'No').",
                },
                "payment_method": {
                    "type": "string",
                    "enum": list(PAYMENT_METHOD_OPTIONS),
                    "description": "Optional counterfactual payment method.",
                },
            },
            "required": ["customer_id"],
            "additionalProperties": False,
        },
    ),
    ToolDefinition(
        name="get_drift_and_model_status",
        description=(
            "Return champion model metadata, Cost-Optimal Cutoff, CostMatrix, weekly Population "
            "Stability Index (PSI) drift summary, prequential Live AUC vs frozen baseline, and "
            "Performance Decay Trigger retraining history."
        ),
        parameters={
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    ),
)


def to_gemini_function_declarations() -> list[types.FunctionDeclaration]:
    """Adapt canonical TOOL_DEFINITIONS to google-genai FunctionDeclaration objects."""
    return [
        types.FunctionDeclaration(
            name=tool.name,
            description=tool.description,
            parameters_json_schema=tool.parameters,
        )
        for tool in TOOL_DEFINITIONS
    ]


def to_openai_tools() -> list[dict[str, Any]]:
    """Adapt canonical TOOL_DEFINITIONS to OpenAI / OpenRouter / Groq tool schemas."""
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            },
        }
        for tool in TOOL_DEFINITIONS
    ]


def _safe_float(value: Any) -> float | None:
    """Convert a scalar to a finite Python float, or None if NaN/missing."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


class CopilotToolbox:
    """Strictly read-only analytical toolbox grounded in the production holdout and drift artifacts."""

    def __init__(
        self,
        bundle: ModelBundle,
        cohort_df: pd.DataFrame,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        explainer: Any | None = None,
        drift_df: pd.DataFrame | None = None,
        feature_psi_df: pd.DataFrame | None = None,
    ) -> None:
        self._bundle = bundle
        self._cohort_df = cohort_df
        self._X_test = X_test
        self._X_test_reset = X_test.reset_index(drop=True)
        self._y_test = y_test
        self._explainer = explainer
        self._drift_df = drift_df
        self._feature_psi_df = feature_psi_df

    def _find_customer_row(self, customer_id: str) -> pd.Series | None:
        if not customer_id or not isinstance(customer_id, str):
            return None
        target = customer_id.strip()
        matches = self._cohort_df[self._cohort_df["customer_id"] == target]
        if matches.empty:
            return None
        return matches.iloc[0]

    def get_portfolio_summary(
        self,
        targeting_mode: Literal["high_only", "high_and_medium", "top_k"] = "high_only",
        top_k: int | None = None,
        save_rate: float = 0.35,
        offer_cost: float = 20.0,
        value_basis: Literal["annualized_revenue", "cltv"] = "annualized_revenue",
        scale_full_base: bool = False,
    ) -> dict[str, Any]:
        """Return grounded holdout portfolio KPIs, risk tier counts, and retention ROI."""
        try:
            roi = compute_grounded_holdout_roi(
                self._cohort_df,
                targeting_mode=targeting_mode,
                top_k=top_k,
                save_rate=float(save_rate),
                offer_cost=float(offer_cost),
                value_basis=value_basis,
                scale_full_base=bool(scale_full_base),
            )
        except ValueError as exc:
            return {"error": str(exc)}

        financial = compute_holdout_financial_impact(
            bundle=self._bundle,
            X_test=self._X_test,
            y_test=self._y_test,
        )
        tier_counts = {
            tier: int((self._cohort_df["risk_tier"] == tier).sum())
            for tier in ("High", "Medium", "Low")
        }

        return {
            "holdout_size": roi.holdout_size,
            "tier_counts": tier_counts,
            "optimal_cutoff": round(float(financial["optimal_cutoff"]), 4),
            "cost_matrix": {
                "cost_fn": float(financial["cost_matrix"].cost_fn),
                "cost_fp": float(financial["cost_matrix"].cost_fp),
            },
            "cutoff_financial_impact": {
                "net_savings_vs_default_0_50": round(float(financial["net_savings"]), 2),
                "loss_reduction_pct": round(float(financial["pct_reduction"]), 2),
                "additional_churners_captured": int(financial["captured_delta"]),
                "optimal_recall": round(float(financial["optimal"]["recall"]), 4),
                "optimal_precision": round(float(financial["optimal"]["precision"]), 4),
            },
            "targeting_mode": roi.targeting_mode,
            "value_basis": roi.value_basis,
            "scale_factor": roi.scale_factor,
            "targeted_count": roi.targeted_count,
            "expected_churners_reached": round(roi.expected_churners_reached, 2),
            "expected_saves": round(roi.expected_saves, 2),
            "gross_value_protected": round(roi.gross_value_protected, 2),
            "campaign_cost": round(roi.campaign_cost, 2),
            "net_value_protected": round(roi.net_value_protected, 2),
            "net_roi_pct": round(roi.net_roi_pct, 2),
            "gross_return_multiple": round(roi.gross_return_multiple, 2),
        }

    def list_high_risk_customers(
        self,
        limit: int = 10,
        risk_tier: str | None = None,
        contract: str | None = None,
        min_monthly_charges: float | None = None,
    ) -> dict[str, Any]:
        """List top holdout customers sorted by churn probability with clamped limit 1..25."""
        try:
            clamped_limit = max(1, min(25, int(limit)))
        except (TypeError, ValueError):
            clamped_limit = 10

        filtered = self._cohort_df
        if risk_tier is not None:
            filtered = filtered[filtered["risk_tier"] == risk_tier]
        if contract is not None:
            filtered = filtered[filtered["contract"] == contract]
        if min_monthly_charges is not None:
            filtered = filtered[filtered["monthly_charges"] >= float(min_monthly_charges)]

        total_matching = int(len(filtered))
        top_df = filtered.sort_values(by="churn_prob", ascending=False, kind="mergesort").head(
            clamped_limit
        )

        customers = [
            {
                "customer_id": str(row["customer_id"]),
                "churn_prob": round(float(row["churn_prob"]), 4),
                "risk_tier": str(row["risk_tier"]),
                "contract": str(row["contract"]),
                "tenure_months": float(row["tenure_months"]),
                "monthly_charges": round(float(row["monthly_charges"]), 2),
                "annual_value": round(float(row["annual_value"]), 2),
                "cltv": round(float(row["cltv"]), 2),
                "payment_method": str(row["payment_method"]),
                "playbook_title": str(row["playbook_title"]),
            }
            for _, row in top_df.iterrows()
        ]

        return {
            "limit_applied": clamped_limit,
            "total_matching": total_matching,
            "returned_count": len(customers),
            "filters": {
                "risk_tier": risk_tier,
                "contract": contract,
                "min_monthly_charges": min_monthly_charges,
            },
            "customers": customers,
        }

    def lookup_customer(self, customer_id: str) -> dict[str, Any]:
        """Look up a single customer's profile, churn risk, and retention playbook."""
        row = self._find_customer_row(customer_id)
        if row is None:
            return {
                "found": False,
                "customer_id": str(customer_id),
                "error": f"Customer '{customer_id}' was not found in the scored holdout cohort.",
            }

        pos = int(row["pos"])
        profile = decode_encoded_row_to_profile(self._X_test_reset.iloc[pos])
        tier = str(row["risk_tier"])
        playbook = get_risk_playbook(tier)

        return {
            "found": True,
            "customer_id": str(row["customer_id"]),
            "churn_prob": round(float(row["churn_prob"]), 4),
            "risk_tier": tier,
            "flagged": bool(row["flagged"]),
            "optimal_cutoff": round(float(self._bundle.metadata.optimal_threshold), 4),
            "playbook": {
                "title": playbook.action_title,
                "summary": playbook.action_summary,
                "badge_color": playbook.badge_color,
            },
            "profile": profile,
        }

    def explain_customer(self, customer_id: str, top_n: int = 5) -> dict[str, Any]:
        """Return local parent-grouped SHAP risk drivers and protective factors for a customer."""
        row = self._find_customer_row(customer_id)
        if row is None:
            return {
                "found": False,
                "customer_id": str(customer_id),
                "error": f"Customer '{customer_id}' was not found in the scored holdout cohort.",
            }

        try:
            clamped_top_n = max(1, min(15, int(top_n)))
        except (TypeError, ValueError):
            clamped_top_n = 5

        pos = int(row["pos"])
        row_df = self._X_test_reset.iloc[[pos]]
        explanation = explain_customer_instance(
            self._bundle.model,
            row_df,
            explainer=self._explainer,
        )

        return {
            "found": True,
            "customer_id": str(row["customer_id"]),
            "churn_prob": round(float(row["churn_prob"]), 4),
            "risk_tier": str(row["risk_tier"]),
            "base_value": round(float(explanation.base_value), 4),
            "attribution_method": explanation.attribution_method,
            "risk_drivers": [
                {"feature": feat, "shap": round(float(val), 4)}
                for feat, val in explanation.risk_drivers[:clamped_top_n]
            ],
            "protective_factors": [
                {"feature": feat, "shap": round(float(val), 4)}
                for feat, val in explanation.protective_factors[:clamped_top_n]
            ],
        }

    def simulate_what_if(
        self,
        customer_id: str,
        contract: str | None = None,
        monthly_charges: float | None = None,
        tech_support: str | None = None,
        online_security: str | None = None,
        payment_method: str | None = None,
    ) -> dict[str, Any]:
        """Evaluate an ephemeral 5-lever Counterfactual What-If Simulation for a customer."""
        row = self._find_customer_row(customer_id)
        if row is None:
            return {
                "found": False,
                "customer_id": str(customer_id),
                "error": f"Customer '{customer_id}' was not found in the scored holdout cohort.",
            }

        overrides: dict[str, Any] = {}
        if contract is not None:
            overrides["contract"] = contract
        if monthly_charges is not None:
            overrides["monthly_charges"] = monthly_charges
        if tech_support is not None:
            overrides["tech_support"] = tech_support
        if online_security is not None:
            overrides["online_security"] = online_security
        if payment_method is not None:
            overrides["payment_method"] = payment_method

        pos = int(row["pos"])
        base_profile = decode_encoded_row_to_profile(self._X_test_reset.iloc[pos])

        try:
            result = evaluate_what_if_scenario(
                base_profile=base_profile,
                overrides=overrides,
                bundle=self._bundle,
                explainer=self._explainer,
                top_k_shifts=3,
            )
        except ValueError as exc:
            return {
                "found": True,
                "customer_id": str(row["customer_id"]),
                "error": str(exc),
            }

        return {
            "found": True,
            "customer_id": str(row["customer_id"]),
            "overrides_applied": overrides,
            "before_prob": round(float(result.before_prob), 4),
            "after_prob": round(float(result.after_prob), 4),
            "delta_pp": round(float(result.delta_pp), 2),
            "before_tier": result.before_tier,
            "after_tier": result.after_tier,
            "cutoff": round(float(result.cutoff), 4),
            "top_shap_shifts": [
                {
                    "feature": entry.feature,
                    "before_shap": round(float(entry.before_shap), 4),
                    "after_shap": round(float(entry.after_shap), 4),
                    "delta_shap": round(float(entry.delta_shap), 4),
                }
                for entry in result.top_shap_shifts
            ],
        }

    def get_drift_and_model_status(self) -> dict[str, Any]:
        """Return champion model metadata, CostMatrix, PSI summary, Live AUC, and retraining history."""
        meta = self._bundle.metadata
        cost_matrix = CostMatrix()
        status: dict[str, Any] = {
            "champion": {
                "algorithm": meta.algorithm,
                "optimal_threshold": round(float(meta.optimal_threshold), 4),
                "holdout_roc_auc": round(float(meta.holdout_roc_auc), 4),
                "holdout_pr_auc": round(float(meta.holdout_pr_auc), 4),
                "holdout_brier_score": round(float(meta.holdout_brier_score), 4),
                "cv_auc_mean": round(float(meta.cv_auc_mean), 4),
                "cv_auc_std": round(float(meta.cv_auc_std), 4),
                "test_samples": int(meta.test_samples),
                "timestamp": meta.timestamp,
            },
            "cost_matrix": {
                "cost_fn": float(cost_matrix.cost_fn),
                "cost_fp": float(cost_matrix.cost_fp),
            },
        }

        if self._drift_df is None or self._drift_df.empty:
            status["drift_data_available"] = False
            return status

        df = self._drift_df.sort_values(by="week", ascending=True)
        latest = df.iloc[-1]

        retrain_rows = df[df["retrained"].astype(bool)] if "retrained" in df.columns else pd.DataFrame()
        retraining_history = [
            {
                "week": int(r["week"]),
                "trigger_reason": str(r.get("trigger_reason", "")),
                "n_labeled": int(r["n_labeled"]) if pd.notna(r.get("n_labeled")) else 0,
                "psi_max": _safe_float(r.get("psi_max")),
                "retrain_model_auc_recent": _safe_float(r.get("retrain_model_auc_recent")),
            }
            for _, r in retrain_rows.iterrows()
        ]

        top_drifting_features: list[dict[str, Any]] = []
        if self._feature_psi_df is not None and not self._feature_psi_df.empty:
            last_col = self._feature_psi_df.columns[-1]
            top_series = self._feature_psi_df[last_col].dropna().sort_values(ascending=False).head(5)
            top_drifting_features = [
                {"feature": str(feat), "latest_psi": round(float(val), 4)}
                for feat, val in top_series.items()
            ]

        labeled_df = df[df["retrain_model_auc_recent"].notna()] if "retrain_model_auc_recent" in df.columns else pd.DataFrame()
        latest_labeled = labeled_df.iloc[-1] if not labeled_df.empty else latest

        status["drift_data_available"] = True
        status["psi_summary"] = {
            "weeks_monitored": int(len(df)),
            "latest_week": int(latest["week"]),
            "latest_psi_mean": _safe_float(latest.get("psi_mean")),
            "latest_psi_max": _safe_float(latest.get("psi_max")),
            "latest_psi_status": str(latest.get("psi_status", "Unknown")),
            "max_psi_observed": _safe_float(df["psi_max"].max()) if "psi_max" in df.columns else None,
            "top_drifting_features": top_drifting_features,
        }
        status["live_auc"] = {
            "latest_labeled_week": int(latest_labeled["week"]),
            "latest_retrain_live_auc": _safe_float(latest_labeled.get("retrain_model_auc_recent")),
            "latest_never_retrain_live_auc": _safe_float(latest_labeled.get("never_retrain_auc_live")),
            "latest_never_retrain_reference_auc": _safe_float(
                latest_labeled.get("never_retrain_auc_reference")
            ),
            "peak_live_auc": _safe_float(df["best_retrain_auc"].max()) if "best_retrain_auc" in df.columns else None,
        }
        status["retraining_history"] = retraining_history
        return status

    def execute_tool(self, name: str, args: dict[str, Any] | None) -> tuple[dict[str, Any], str]:
        """Dispatch a read-only tool call by name and return (result_dict, human_summary)."""
        kwargs = dict(args or {})
        dispatch = {
            "get_portfolio_summary": self.get_portfolio_summary,
            "list_high_risk_customers": self.list_high_risk_customers,
            "lookup_customer": self.lookup_customer,
            "explain_customer": self.explain_customer,
            "simulate_what_if": self.simulate_what_if,
            "get_drift_and_model_status": self.get_drift_and_model_status,
        }
        handler = dispatch.get(name)
        if handler is None:
            result = {"error": f"Unknown tool '{name}'."}
            return result, f"Unknown tool '{name}'"

        try:
            result = handler(**kwargs)
        except TypeError as exc:
            result = {"error": f"Invalid arguments for '{name}': {exc}"}
            return result, f"{name} failed: invalid arguments"

        return result, _summarize_tool_result(name, result)


def _summarize_tool_result(name: str, result: dict[str, Any]) -> str:
    """Produce a concise one-line audit summary for ToolCallTrace."""
    if "error" in result and not result.get("found", True):
        return f"{name}: customer not found"
    if "error" in result:
        return f"{name}: error ({result['error']})"
    if name == "get_portfolio_summary":
        return (
            f"Targeted {result.get('targeted_count')} accounts "
            f"({result.get('targeting_mode')}); net value ${result.get('net_value_protected', 0):,.0f}"
        )
    if name == "list_high_risk_customers":
        return (
            f"Returned {result.get('returned_count')} of "
            f"{result.get('total_matching')} matching customers"
        )
    if name == "lookup_customer":
        return (
            f"Customer {result.get('customer_id')}: "
            f"{float(result.get('churn_prob', 0.0)) * 100:.1f}% ({result.get('risk_tier')})"
        )
    if name == "explain_customer":
        return (
            f"Explained {result.get('customer_id')}: "
            f"{len(result.get('risk_drivers', []))} risk drivers, "
            f"{len(result.get('protective_factors', []))} protective factors"
        )
    if name == "simulate_what_if":
        return (
            f"What-If {result.get('customer_id')}: "
            f"{float(result.get('before_prob', 0.0)) * 100:.1f}% -> "
            f"{float(result.get('after_prob', 0.0)) * 100:.1f}% "
            f"({float(result.get('delta_pp', 0.0)):+.1f} pp)"
        )
    if name == "get_drift_and_model_status":
        if not result.get("drift_data_available"):
            return "Champion metadata loaded; drift data unavailable"
        psi = result.get("psi_summary", {})
        return (
            f"Week {psi.get('latest_week')} status: {psi.get('latest_psi_status')}, "
            f"{len(result.get('retraining_history', []))} retrain event(s)"
        )
    return f"Executed {name}"


def extract_structured_payload(
    executed_tools: list[tuple[str, dict[str, Any]]],
) -> StructuredPayload:
    """Extract optional structured UI artifacts (risk_tier, table, shap_drivers, what_if_delta)."""
    risk_tier: Literal["Low", "Medium", "High"] | None = None
    table: StructuredTable | None = None
    shap_drivers: StructuredShapDrivers | None = None
    what_if_delta: StructuredWhatIfDelta | None = None

    for name, result in executed_tools:
        if not isinstance(result, dict) or "error" in result:
            continue

        if name == "list_high_risk_customers":
            customers = result.get("customers", [])
            if customers:
                columns = [
                    "customer_id",
                    "churn_prob",
                    "risk_tier",
                    "contract",
                    "tenure_months",
                    "monthly_charges",
                ]
                rows = [[c.get(col) for col in columns] for c in customers]
                table = StructuredTable(columns=columns, rows=rows)

        elif name == "lookup_customer" and result.get("found"):
            tier = result.get("risk_tier")
            if tier in ("Low", "Medium", "High"):
                risk_tier = tier

        elif name == "explain_customer" and result.get("found"):
            tier = result.get("risk_tier")
            if tier in ("Low", "Medium", "High"):
                risk_tier = tier
            shap_drivers = StructuredShapDrivers(
                risk_drivers=list(result.get("risk_drivers", [])),
                protective_factors=list(result.get("protective_factors", [])),
            )

        elif name == "simulate_what_if" and result.get("found"):
            after_tier = result.get("after_tier")
            if after_tier in ("Low", "Medium", "High"):
                risk_tier = after_tier
            what_if_delta = StructuredWhatIfDelta(
                before_prob=float(result["before_prob"]),
                after_prob=float(result["after_prob"]),
                delta_pp=float(result["delta_pp"]),
                before_tier=str(result["before_tier"]),
                after_tier=str(result["after_tier"]),
            )

    return StructuredPayload(
        risk_tier=risk_tier,
        table=table,
        shap_drivers=shap_drivers,
        what_if_delta=what_if_delta,
    )
