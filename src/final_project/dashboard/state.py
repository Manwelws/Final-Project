"""Data loading, caching, session state management, and business KPI calculations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import logging
import lzma
import math
from pathlib import Path
from pickle import UnpicklingError
from typing import Any, Literal
from urllib.parse import unquote, urlsplit
import zipfile
import zlib

import numpy as np
import pandas as pd
import streamlit as st
from mlflow.exceptions import MlflowException
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError

from final_project.data import get_stratified_split, load_features_and_target
from final_project.domain.cost import CostMatrix
from final_project.domain.risk import get_risk_playbook
from final_project.evaluation import compute_metrics_at_threshold
from final_project.explainability import (
    CustomerExplanation,
    explain_customer_instance,
    get_or_create_explainer,
)
from final_project.registry import ModelBundle
from final_project.serving.adapter import encode_raw_profile

logger = logging.getLogger(__name__)


@st.cache_data(show_spinner=False)
def load_clean_dataset(data_dir: str = "data/processed") -> tuple[pd.DataFrame, pd.Series, pd.DataFrame | None]:
    """Load cleaned numeric features, churn target, and full cleaned dataframe."""
    base = Path(data_dir)
    full_path = base / "Telco_customer_churn_cleaned.csv"

    X, y = load_features_and_target(base)
    full_df = pd.read_csv(full_path) if full_path.exists() else None
    return X, y, full_df


def split_model_holdout(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    test_samples: int | None = None,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Reproduce the training holdout from its recorded sample count and seed."""
    if test_samples in (None, 0):
        return get_stratified_split(X, y, random_state=random_state)
    return get_stratified_split(X, y, test_size=test_samples, random_state=random_state)


class ModelArtifactLoadError(ValueError):
    """The production model artifact is missing, corrupt, or incompatible."""


@st.cache_resource(show_spinner=False)
def load_model_bundle(model_dir: str = "models") -> ModelBundle:
    """Load and cache the trained production ModelBundle."""
    try:
        return ModelBundle.load(Path(model_dir))
    except (
        OSError, ValueError, EOFError, UnpicklingError, ImportError, LookupError,
        AttributeError, TypeError, RuntimeError, lzma.LZMAError, zlib.error,
    ) as exc:
        raise ModelArtifactLoadError(str(exc)) from exc


@st.cache_data(show_spinner=False)
def load_metadata(model_dir: str = "models") -> dict[str, Any]:
    """Load and normalize optional dashboard metadata from models/metadata.json."""
    meta_path = Path(model_dir) / "metadata.json"
    if not meta_path.exists():
        return {}
    try:
        with meta_path.open(encoding="utf-8") as f:
            metadata = json.load(f)
        if not isinstance(metadata, dict):
            raise ValueError("Expected a JSON object")
    except (OSError, ValueError) as exc:
        logger.warning("Failed reading model metadata from %s: %s", meta_path, exc)
        return {}
    for key in ("optimal_threshold", "holdout_roc_auc", "cv_auc_mean", "cv_auc_std"):
        if key not in metadata:
            continue
        value = metadata[key]
        try:
            number = float(value) if type(value) in (int, float, str) else math.nan
        except (ValueError, OverflowError):
            number = math.nan
        metadata[key] = number if math.isfinite(number) else None

    features = metadata.get("features", [])
    if not isinstance(features, list) or any(
        not isinstance(name, str) or not name.strip() for name in features
    ):
        metadata["features"] = None
    if not isinstance(metadata.get("algorithm", ""), str):
        metadata.pop("algorithm")
    return metadata


@st.cache_data(show_spinner=False)
def load_drift_metrics(drift_path: str = "data/drift/drift_metrics.csv") -> pd.DataFrame:
    """Load drift monitoring metrics from the simulation."""
    path = Path(drift_path)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_retraining_logs(retrain_dir: str = "models/retrained") -> dict[int, dict[str, Any]]:
    """Load retraining metadata across simulated weeks."""
    base = Path(retrain_dir)
    if not base.exists() and retrain_dir == "models/retrained":
        fallback = Path("data/retraining")
        if fallback.exists():
            base = fallback
    logs: dict[int, dict[str, Any]] = {}
    if not base.exists():
        return logs

    for week_dir in sorted(base.glob("week_*")):
        try:
            week_num = int(week_dir.name.split("_")[1])
            meta_file = week_dir / "metrics.json"
            if meta_file.exists():
                with open(meta_file, "r", encoding="utf-8") as f:
                    logs[week_num] = json.load(f)
        except (ValueError, IndexError, json.JSONDecodeError, OSError) as exc:
            logger.warning("Failed parsing retraining log in %s: %s", week_dir, exc)
            continue
    return logs


@st.cache_data(show_spinner=False)
def load_feature_psi_matrix(
    reference_path: str = "data/reference/X_reference.csv",
    live_features_dir: str = "data/live/features",
) -> pd.DataFrame:
    """Compute and cache the 27-feature x 8-week Population Stability Index (PSI) matrix."""
    ref_file = Path(reference_path)
    live_dir = Path(live_features_dir)
    if not ref_file.exists() or not live_dir.exists():
        return pd.DataFrame()

    from final_project.drift import compute_dataset_psi

    ref_df = pd.read_csv(ref_file)
    meta_cols = {"customer_id", "Churn Value", "feature_available_week", "label_release_week"}
    feature_cols = [c for c in ref_df.columns if c not in meta_cols]
    ref_features = ref_df[feature_cols]

    weekly_records: dict[str, dict[str, float]] = {}
    for w in range(1, 9):
        feat_file = live_dir / f"week_{w}_features.csv"
        if not feat_file.exists():
            continue
        w_df = pd.read_csv(feat_file)
        common_cols = [c for c in feature_cols if c in w_df.columns]
        psi_res = compute_dataset_psi(ref_features[common_cols], w_df[common_cols])
        weekly_records[f"Week {w}"] = psi_res["feature_psi"]


    if not weekly_records:
        return pd.DataFrame()

    return pd.DataFrame(weekly_records)


@st.cache_data(show_spinner=False, ttl=60)
def load_mlflow_runs(
    tracking_uri: str = "sqlite:///mlflow.db",
    experiment_name: str = "churn_retraining_optimization",
) -> pd.DataFrame:
    """Retrieve MLflow experiment runs or return an empty DataFrame if store is absent/empty."""
    try:
        effective_uri = tracking_uri
        if tracking_uri.startswith(("sqlite:", "sqlite+")):
            sqlite_url = make_url(tracking_uri)
            db_file = sqlite_url.database
            if db_file and sqlite_url.query.get("uri") == "true" and db_file.startswith("file:"):
                db_file = None if sqlite_url.query.get("mode") == "memory" else unquote(urlsplit(db_file).path)
            if db_file and db_file != ":memory:" and not Path(db_file).is_file():
                if tracking_uri == "sqlite:///mlflow.db" and Path("mlruns").is_dir():
                    effective_uri = "file:./mlruns"
                else:
                    logger.debug("MLflow tracking store is missing at %s", db_file)
                    return pd.DataFrame()

        import mlflow

        mlflow.set_tracking_uri(effective_uri)
        exp = mlflow.get_experiment_by_name(experiment_name)
        if exp is not None:
            runs_df = mlflow.search_runs(experiment_ids=[exp.experiment_id])
            if not runs_df.empty:
                if "tags.mlflow.runName" in runs_df.columns and "run_name" not in runs_df.columns:
                    runs_df["run_name"] = runs_df["tags.mlflow.runName"]
                elif "run_name" not in runs_df.columns:
                    runs_df["run_name"] = runs_df["run_id"]
                return runs_df
    except (MlflowException, SQLAlchemyError, OSError, ValueError) as exc:
        logger.warning("Failed loading MLflow runs from %s: %s", tracking_uri, exc)

    return pd.DataFrame()



def calculate_confusion_at_cutoff(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cutoff: float,
    cost_matrix: CostMatrix | None = None,
) -> dict[str, Any]:
    """Calculate confusion metrics, rates, and business cost for a given decision cutoff."""
    cost_matrix = cost_matrix or CostMatrix()
    m = compute_metrics_at_threshold(
        y_true=y_true,
        y_probs=y_prob,
        threshold=cutoff,
        cost_fn=cost_matrix.cost_fn,
        cost_fp=cost_matrix.cost_fp,
    )

    return {
        "cutoff": cutoff,
        "tp": m.tp,
        "fp": m.fp,
        "tn": m.tn,
        "fn": m.fn,
        "recall": m.recall,
        "precision": m.precision,
        "fpr": m.fpr,
        "f1": m.f1,
        "total_cost": m.cost,
    }



def compute_holdout_financial_impact(
    bundle: ModelBundle,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cost_fn: float | None = None,
    cost_fp: float | None = None,
    optimal_cutoff: float | None = None,
) -> dict[str, Any]:
    """Compute financial ROI and threshold comparison on the holdout test set."""
    defaults = CostMatrix()
    cost_matrix = CostMatrix(
        cost_fn=defaults.cost_fn if cost_fn is None else cost_fn,
        cost_fp=defaults.cost_fp if cost_fp is None else cost_fp,
    )
    cutoff = optimal_cutoff if optimal_cutoff is not None else bundle.metadata.optimal_threshold

    y_prob = bundle.predict_proba(X_test)
    y_true = np.asarray(y_test)

    default_res = calculate_confusion_at_cutoff(y_true, y_prob, cutoff=0.50, cost_matrix=cost_matrix)
    optimal_res = calculate_confusion_at_cutoff(y_true, y_prob, cutoff=cutoff, cost_matrix=cost_matrix)

    net_savings = default_res["total_cost"] - optimal_res["total_cost"]
    pct_reduction = (net_savings / default_res["total_cost"] * 100) if default_res["total_cost"] > 0 else 0.0
    captured_delta = optimal_res["tp"] - default_res["tp"]

    return {
        "cost_matrix": cost_matrix,
        "optimal_cutoff": cutoff,
        "default": default_res,
        "optimal": optimal_res,
        "net_savings": net_savings,
        "pct_reduction": pct_reduction,
        "captured_delta": captured_delta,
        "total_holdout_churners": int(np.sum(y_true == 1)),
        "total_holdout_samples": len(y_true),
    }


def align_customer_ids(
    row_indices: Sequence[int] | pd.Index,
    raw_excel_path: Path | str = "data/raw/Telco_customer_churn.xlsx",
) -> list[str]:
    """Align positional row indices to IBM CustomerID values, with deterministic fallback."""
    indices = list(row_indices)
    fallback = [f"HOLDOUT-{i + 1:04d}" for i in range(len(indices))]
    path = Path(raw_excel_path)
    if not path.exists():
        return fallback

    try:
        raw_df = pd.read_excel(path, usecols=["CustomerID"])
        raw_ids = raw_df["CustomerID"]
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        logger.warning("Failed reading CustomerID column from %s: %s", path, exc)
        return fallback

    n_rows = len(raw_ids)
    aligned: list[str] = []
    for pos, idx in enumerate(indices):
        int_idx = int(idx)
        if 0 <= int_idx < n_rows:
            aligned.append(str(raw_ids.iloc[int_idx]))
        else:
            aligned.append(f"HOLDOUT-{pos + 1:04d}")
    return aligned


def _flag_yes_no(row: pd.Series, col: str) -> str:
    return "Yes" if float(row.get(col, 0.0)) >= 0.5 else "No"


def decode_encoded_row_to_profile(row: pd.Series) -> dict[str, Any]:
    """Decode a 27-feature numeric/one-hot row into human-readable raw customer attributes."""
    if float(row.get("Internet Service_Fiber optic", 0.0)) >= 0.5:
        internet_service = "Fiber optic"
    elif float(row.get("Internet Service_DSL", 0.0)) >= 0.5:
        internet_service = "DSL"
    else:
        internet_service = "No"

    if float(row.get("Contract_Two year", 0.0)) >= 0.5:
        contract = "Two year"
    elif float(row.get("Contract_One year", 0.0)) >= 0.5:
        contract = "One year"
    else:
        contract = "Month-to-month"

    if float(row.get("Payment Method_Electronic check", 0.0)) >= 0.5:
        payment_method = "Electronic check"
    elif float(row.get("Payment Method_Bank transfer (automatic)", 0.0)) >= 0.5:
        payment_method = "Bank transfer (automatic)"
    elif float(row.get("Payment Method_Credit card (automatic)", 0.0)) >= 0.5:
        payment_method = "Credit card (automatic)"
    else:
        payment_method = "Mailed check"

    return {
        "gender": "Male" if float(row.get("Gender", 0.0)) >= 0.5 else "Female",
        "senior_citizen": _flag_yes_no(row, "Senior Citizen"),
        "partner": _flag_yes_no(row, "Partner"),
        "dependents": _flag_yes_no(row, "Dependents"),
        "tenure_months": float(row.get("Tenure Months", 0.0)),
        "phone_service": _flag_yes_no(row, "Phone Service"),
        "multiple_lines": _flag_yes_no(row, "Multiple Lines"),
        "internet_service": internet_service,
        "online_security": _flag_yes_no(row, "Online Security"),
        "online_backup": _flag_yes_no(row, "Online Backup"),
        "device_protection": _flag_yes_no(row, "Device Protection"),
        "tech_support": _flag_yes_no(row, "Tech Support"),
        "streaming_tv": _flag_yes_no(row, "Streaming TV"),
        "streaming_movies": _flag_yes_no(row, "Streaming Movies"),
        "contract": contract,
        "paperless_billing": _flag_yes_no(row, "Paperless Billing"),
        "payment_method": payment_method,
        "monthly_charges": float(row.get("Monthly Charges", 0.0)),
        "total_charges": float(row.get("Total Charges", 0.0)),
        "cltv": float(row.get("CLTV", 0.0)),
    }


def build_scored_holdout_cohort(
    bundle: ModelBundle,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    raw_excel_path: Path | str = "data/raw/Telco_customer_churn.xlsx",
) -> pd.DataFrame:
    """Score the holdout slice and assemble an operational triage table sorted by churn risk."""
    risk_pred = bundle.predict_risk(X_test)
    customer_ids = align_customer_ids(X_test.index, raw_excel_path=raw_excel_path)
    X_reset = X_test.reset_index(drop=True)
    y_reset = y_test.reset_index(drop=True)

    records: list[dict[str, Any]] = []
    for pos in range(len(X_reset)):
        profile = decode_encoded_row_to_profile(X_reset.iloc[pos])
        tier = str(risk_pred.risk_tiers[pos])
        playbook = get_risk_playbook(tier)
        monthly_charges = float(profile["monthly_charges"])
        records.append(
            {
                "pos": pos,
                "customer_id": customer_ids[pos],
                "churn_prob": float(risk_pred.probabilities[pos]),
                "risk_tier": tier,
                "flagged": bool(risk_pred.predictions[pos] == 1),
                "badge_color": playbook.badge_color,
                "playbook_title": playbook.action_title,
                "playbook_summary": playbook.action_summary,
                "contract": profile["contract"],
                "internet_service": profile["internet_service"],
                "payment_method": profile["payment_method"],
                "tenure_months": float(profile["tenure_months"]),
                "monthly_charges": monthly_charges,
                "annual_value": round(monthly_charges * 12.0, 2),
                "cltv": float(profile["cltv"]),
                "tech_support": profile["tech_support"],
                "online_security": profile["online_security"],
                "actual_churn": int(y_reset.iloc[pos]),
            }
        )

    columns = [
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
    cohort_df = pd.DataFrame(records, columns=columns)
    return cohort_df.sort_values(by="churn_prob", ascending=False, kind="mergesort").reset_index(
        drop=True
    )


@st.cache_data(show_spinner=False)
def load_scored_holdout_cohort(
    data_dir: str = "data/processed",
    model_dir: str = "models",
    raw_excel_path: str = "data/raw/Telco_customer_churn.xlsx",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, float]:
    """Load, split, and score the production holdout cohort with caching."""
    X, y, _ = load_clean_dataset(data_dir)
    bundle = load_model_bundle(model_dir)
    _, X_test, _, y_test = split_model_holdout(
        X,
        y,
        test_samples=bundle.metadata.test_samples,
        random_state=bundle.metadata.random_state,
    )
    cohort_df = build_scored_holdout_cohort(
        bundle=bundle,
        X_test=X_test,
        y_test=y_test,
        raw_excel_path=raw_excel_path,
    )
    return cohort_df, X_test, y_test, float(bundle.metadata.optimal_threshold)


@dataclass(frozen=True)
class GroundedROIResult:
    """Expected-value retention ROI grounded on scored holdout accounts."""

    targeting_mode: str
    value_basis: str
    holdout_size: int
    scale_factor: float
    targeted_count: int
    expected_churners_reached: float
    expected_saves: float
    gross_value_protected: float
    campaign_cost: float
    net_value_protected: float
    net_roi_pct: float
    gross_return_multiple: float


def compute_grounded_holdout_roi(
    cohort_df: pd.DataFrame,
    *,
    targeting_mode: Literal["high_only", "high_and_medium", "top_k"] = "high_only",
    top_k: int | None = None,
    save_rate: float = 0.35,
    offer_cost: float | None = None,
    value_basis: Literal["annualized_revenue", "cltv"] = "annualized_revenue",
    scale_full_base: bool = False,
    full_base_multiplier: float = 5.0,
) -> GroundedROIResult:
    """Compute grounded expected-value retention ROI on a scored holdout cohort."""
    if not (0.0 <= save_rate <= 1.0):
        raise ValueError(f"save_rate must be between 0.0 and 1.0, got {save_rate!r}")

    effective_offer_cost = CostMatrix().cost_fp if offer_cost is None else float(offer_cost)
    if effective_offer_cost < 0.0:
        raise ValueError(f"offer_cost must be >= 0.0, got {effective_offer_cost!r}")

    if targeting_mode not in {"high_only", "high_and_medium", "top_k"}:
        raise ValueError(
            f"targeting_mode must be one of 'high_only', 'high_and_medium', 'top_k', got {targeting_mode!r}"
        )

    if value_basis not in {"annualized_revenue", "cltv"}:
        raise ValueError(
            f"value_basis must be 'annualized_revenue' or 'cltv', got {value_basis!r}"
        )

    if full_base_multiplier <= 0.0:
        raise ValueError(f"full_base_multiplier must be > 0.0, got {full_base_multiplier!r}")

    if targeting_mode == "high_only":
        targeted = cohort_df[cohort_df["risk_tier"] == "High"]
    elif targeting_mode == "high_and_medium":
        targeted = cohort_df[cohort_df["risk_tier"].isin(["High", "Medium"])]
    else:
        if top_k is None or int(top_k) < 0:
            raise ValueError(f"top_k must be a non-negative integer for targeting_mode='top_k', got {top_k!r}")
        targeted = cohort_df.sort_values(by="churn_prob", ascending=False, kind="mergesort").head(
            int(top_k)
        )

    value_col = "annual_value" if value_basis == "annualized_revenue" else "cltv"
    scale_factor = float(full_base_multiplier) if scale_full_base else 1.0

    probs = targeted["churn_prob"].to_numpy(dtype=float)
    values = targeted[value_col].to_numpy(dtype=float)

    expected_churners_reached = float(np.sum(probs) * scale_factor)
    expected_saves = float(expected_churners_reached * save_rate)
    gross_value_protected = float(np.sum(probs * save_rate * values) * scale_factor)
    campaign_cost = float(len(targeted) * effective_offer_cost * scale_factor)
    net_value_protected = gross_value_protected - campaign_cost
    net_roi_pct = (net_value_protected / campaign_cost * 100.0) if campaign_cost > 0.0 else 0.0
    gross_return_multiple = (gross_value_protected / campaign_cost) if campaign_cost > 0.0 else 0.0

    return GroundedROIResult(
        targeting_mode=targeting_mode,
        value_basis=value_basis,
        holdout_size=len(cohort_df),
        scale_factor=scale_factor,
        targeted_count=int(round(len(targeted) * scale_factor)),
        expected_churners_reached=expected_churners_reached,
        expected_saves=expected_saves,
        gross_value_protected=gross_value_protected,
        campaign_cost=campaign_cost,
        net_value_protected=net_value_protected,
        net_roi_pct=net_roi_pct,
        gross_return_multiple=gross_return_multiple,
    )


WHAT_IF_LEVERS: tuple[str, ...] = (
    "contract",
    "monthly_charges",
    "tech_support",
    "online_security",
    "payment_method",
)

CONTRACT_OPTIONS: tuple[str, ...] = ("Month-to-month", "One year", "Two year")
YES_NO_OPTIONS: tuple[str, ...] = ("No", "Yes")
PAYMENT_METHOD_OPTIONS: tuple[str, ...] = (
    "Electronic check",
    "Mailed check",
    "Bank transfer (automatic)",
    "Credit card (automatic)",
)

_VALID_CONTRACTS: frozenset[str] = frozenset(CONTRACT_OPTIONS)
_VALID_YES_NO: frozenset[str] = frozenset(YES_NO_OPTIONS)
_VALID_PAYMENT_METHODS: frozenset[str] = frozenset(PAYMENT_METHOD_OPTIONS)


@dataclass(frozen=True)
class SHAPShiftEntry:
    """Before/after parent-feature SHAP attribution shift for a What-If counterfactual."""

    feature: str
    before_shap: float
    after_shap: float
    delta_shap: float


@dataclass(frozen=True)
class WhatIfResult:
    """Ephemeral 5-lever What-If counterfactual score, tier shift, and SHAP shift summary."""

    before_prob: float
    after_prob: float
    delta_pp: float
    before_tier: str
    after_tier: str
    cutoff: float
    before_explanation: CustomerExplanation
    after_explanation: CustomerExplanation
    top_shap_shifts: list[SHAPShiftEntry]


@st.cache_resource(show_spinner=False)
def load_shap_explainer(model_dir: str = "models") -> Any:
    """Load and cache a reusable SHAP explainer for the production model."""
    return get_or_create_explainer(load_model_bundle(model_dir).model)


def _validate_what_if_override(key: str, value: Any) -> Any:
    """Validate canonical values for one of the 5 editable What-If levers."""
    if key == "contract":
        if not isinstance(value, str) or value not in _VALID_CONTRACTS:
            raise ValueError(
                f"Invalid contract value {value!r}; expected one of {sorted(_VALID_CONTRACTS)}"
            )
        return value
    if key in ("tech_support", "online_security"):
        if not isinstance(value, str) or value not in _VALID_YES_NO:
            raise ValueError(
                f"Invalid {key} value {value!r}; expected one of {sorted(_VALID_YES_NO)}"
            )
        return value
    if key == "payment_method":
        if not isinstance(value, str) or value not in _VALID_PAYMENT_METHODS:
            raise ValueError(
                f"Invalid payment_method value {value!r}; expected one of {sorted(_VALID_PAYMENT_METHODS)}"
            )
        return value
    if key == "monthly_charges":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Invalid monthly_charges value {value!r}; expected a positive number")
        numeric = float(value)
        if not math.isfinite(numeric) or numeric <= 0.0:
            raise ValueError(f"monthly_charges must be finite and > 0, got {value!r}")
        return numeric
    return value


def _explanation_parent_shap_map(explanation: CustomerExplanation) -> dict[str, float]:
    """Aggregate signed parent-feature SHAP contributions from a CustomerExplanation."""
    shap_map: dict[str, float] = {}
    for feat, val in explanation.risk_drivers:
        shap_map[feat] = shap_map.get(feat, 0.0) + float(val)
    for feat, val in explanation.protective_factors:
        shap_map[feat] = shap_map.get(feat, 0.0) + float(val)
    return shap_map


def evaluate_what_if_scenario(
    base_profile: dict[str, Any],
    overrides: dict[str, Any],
    *,
    bundle: ModelBundle,
    base_explanation: CustomerExplanation | None = None,
    explainer: Any | None = None,
    top_k_shifts: int = 3,
) -> WhatIfResult:
    """Evaluate an ephemeral 5-lever What-If intervention without mutating base_profile."""
    if top_k_shifts < 0:
        raise ValueError(f"top_k_shifts must be >= 0, got {top_k_shifts!r}")

    modified_profile = dict(base_profile)
    for lever in WHAT_IF_LEVERS:
        if lever in overrides:
            modified_profile[lever] = _validate_what_if_override(lever, overrides[lever])

    before_df = encode_raw_profile(base_profile)
    after_df = encode_raw_profile(modified_profile)

    before_risk = bundle.predict_risk(before_df)
    after_risk = bundle.predict_risk(after_df)

    before_prob = float(before_risk.probabilities[0])
    after_prob = float(after_risk.probabilities[0])
    delta_pp = (after_prob - before_prob) * 100.0
    before_tier = str(before_risk.risk_tiers[0])
    after_tier = str(after_risk.risk_tiers[0])
    cutoff = float(before_risk.threshold_applied)

    resolved_before_exp = (
        base_explanation
        if base_explanation is not None
        else explain_customer_instance(bundle.model, before_df, explainer=explainer)
    )
    after_exp = explain_customer_instance(bundle.model, after_df, explainer=explainer)

    before_map = _explanation_parent_shap_map(resolved_before_exp)
    after_map = _explanation_parent_shap_map(after_exp)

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

    return WhatIfResult(
        before_prob=before_prob,
        after_prob=after_prob,
        delta_pp=delta_pp,
        before_tier=before_tier,
        after_tier=after_tier,
        cutoff=cutoff,
        before_explanation=resolved_before_exp,
        after_explanation=after_exp,
        top_shap_shifts=shifts[:top_k_shifts],
    )
