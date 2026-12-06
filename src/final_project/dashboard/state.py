"""Data loading, caching, session state management, and business KPI calculations."""

from __future__ import annotations

import json
import logging
import lzma
import math
from pathlib import Path
from pickle import UnpicklingError
from typing import Any
from urllib.parse import unquote, urlsplit
import zlib

import pandas as pd
import streamlit as st
from mlflow.exceptions import MlflowException
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError

from final_project.analytics import (
    CONTRACT_OPTIONS,
    PAYMENT_METHOD_OPTIONS,
    WHAT_IF_LEVERS,
    YES_NO_OPTIONS,
    GroundedROIResult,
    SHAPShiftEntry,
    WhatIfResult,
    align_customer_ids,
    build_scored_holdout_cohort,
    calculate_confusion_at_cutoff,
    compute_grounded_holdout_roi,
    compute_holdout_financial_impact,
    decode_encoded_row_to_profile,
    evaluate_what_if_scenario,
    split_model_holdout,
)
from final_project.data import load_features_and_target
from final_project.explainability import get_or_create_explainer
from final_project.registry import ModelBundle

logger = logging.getLogger(__name__)

__all__ = [
    "CONTRACT_OPTIONS",
    "GroundedROIResult",
    "ModelArtifactLoadError",
    "PAYMENT_METHOD_OPTIONS",
    "SHAPShiftEntry",
    "WHAT_IF_LEVERS",
    "WhatIfResult",
    "YES_NO_OPTIONS",
    "align_customer_ids",
    "build_scored_holdout_cohort",
    "calculate_confusion_at_cutoff",
    "compute_grounded_holdout_roi",
    "compute_holdout_financial_impact",
    "decode_encoded_row_to_profile",
    "evaluate_what_if_scenario",
    "load_clean_dataset",
    "load_drift_metrics",
    "load_feature_psi_matrix",
    "load_metadata",
    "load_mlflow_runs",
    "load_model_bundle",
    "load_retraining_logs",
    "load_scored_holdout_cohort",
    "load_shap_explainer",
    "split_model_holdout",
]


@st.cache_data(show_spinner=False)
def load_clean_dataset(data_dir: str = "data/processed") -> tuple[pd.DataFrame, pd.Series, pd.DataFrame | None]:
    """Load cleaned numeric features, churn target, and full cleaned dataframe."""
    base = Path(data_dir)
    full_path = base / "Telco_customer_churn_cleaned.csv"

    X, y = load_features_and_target(base)
    full_df = pd.read_csv(full_path) if full_path.exists() else None
    return X, y, full_df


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


@st.cache_resource(show_spinner=False)
def load_shap_explainer(model_dir: str = "models") -> Any:
    """Load and cache a reusable SHAP explainer for the production model."""
    return get_or_create_explainer(load_model_bundle(model_dir).model)
