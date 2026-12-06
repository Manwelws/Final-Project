"""FastAPI application for model serving, prediction, and health monitoring."""

from contextlib import asynccontextmanager
import logging
import lzma
import os
from pathlib import Path
import pickle
import time
from typing import Any
import zlib
from fastapi import FastAPI, HTTPException, status
import pandas as pd
from pydantic import ValidationError

from final_project.analytics import (
    build_scored_holdout_cohort,
    split_model_holdout,
)
from final_project.copilot.service import CopilotService, _load_feature_psi_matrix_pure
from final_project.copilot.tools import CopilotToolbox
from final_project.data import load_features_and_target
from final_project.registry import ModelBundle
from final_project.explainability import explain_customer_instance, get_or_create_explainer
from final_project.serving.schemas import (
    CustomerPredictionRequest,
    SinglePredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    BatchPredictionItem,
    CustomerExplainResponse,
    DriverContribution,
    HealthResponse,
    ChatRequest,
    ChatResponse,
)
from final_project.serving.adapter import (
    resolve_to_dataframe,
    encode_batch_profiles,
    MODEL_FEATURE_NAMES,
)

logger = logging.getLogger(__name__)

MODELS_DIR = Path(os.environ.get("CHURN_MODELS_DIR", "models"))

_MODEL_LOAD_ERRORS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    IndexError,  # Joblib's unpickler can raise this for malformed artifacts.
    AttributeError,
    EOFError,
    ImportError,
    RuntimeError,
    pickle.UnpicklingError,
    zlib.error,
    lzma.LZMAError,
)
_INPUT_RESOLUTION_ERRORS = (ValidationError, ValueError, TypeError, KeyError, OverflowError)
_SHAP_EXPLAIN_ERRORS = (
    ValueError,
    TypeError,
    LookupError,
    AttributeError,
    RuntimeError,
    ArithmeticError,
)
_COPILOT_INIT_ERRORS = (OSError, ValueError, KeyError)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model artifact and metadata into application state on startup."""
    if getattr(app.state, "bundle", None) is None:
        models_dir = Path(os.environ.get("CHURN_MODELS_DIR", "models"))
        try:
            app.state.bundle = ModelBundle.load(model_dir=models_dir)
            logger.info("Successfully loaded ModelBundle from %s on startup", models_dir)
        except _MODEL_LOAD_ERRORS as exc:
            app.state.bundle = None
            app.state.load_error = str(exc)
            logger.error("Failed to load ModelBundle on startup from %s: %s", models_dir, exc, exc_info=True)
    yield


app = FastAPI(
    title="Customer Churn Prediction API",
    description="Production REST microservice for customer churn scoring and retention triage.",
    version="1.0.0",
    lifespan=lifespan,
)


def get_model_bundle() -> ModelBundle:
    """Retrieve the ModelBundle from application state or raise 503."""
    bundle = getattr(app.state, "bundle", None)
    if bundle is not None:
        return bundle
    models_dir = Path(os.environ.get("CHURN_MODELS_DIR", "models"))
    try:
        bundle = ModelBundle.load(model_dir=models_dir)
        app.state.bundle = bundle
        logger.info("Successfully loaded ModelBundle from %s on lazy initialization", models_dir)
        return bundle
    except _MODEL_LOAD_ERRORS as exc:
        logger.error("Failed to load ModelBundle from %s: %s", models_dir, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model artifact unavailable: {exc}",
        )


def get_explainer(bundle: ModelBundle) -> Any:
    """Retrieve or lazily initialize the cached SHAP explainer instance."""
    explainer = getattr(app.state, "explainer", None)
    if explainer is None:
        explainer = get_or_create_explainer(bundle.model)
        app.state.explainer = explainer
    return explainer


def get_copilot_service() -> CopilotService:
    """Retrieve or lazily initialize the cached CopilotService instance."""
    service = getattr(app.state, "copilot_service", None)
    if service is not None:
        return service

    bundle = get_model_bundle()
    explainer = get_explainer(bundle)

    data_dir = Path(os.environ.get("CHURN_DATA_DIR", "data/processed"))
    raw_excel_path = os.environ.get("CHURN_RAW_EXCEL", "data/raw/Telco_customer_churn.xlsx")
    drift_path = Path(os.environ.get("CHURN_DRIFT_CSV", "data/drift/drift_metrics.csv"))
    reference_path = Path(os.environ.get("CHURN_REFERENCE_CSV", "data/reference/X_reference.csv"))
    live_features_dir = Path(os.environ.get("CHURN_LIVE_FEATURES_DIR", "data/live/features"))

    try:
        X, y = load_features_and_target(data_dir)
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
        drift_df = pd.read_csv(drift_path) if drift_path.exists() else None
        feature_psi_df = _load_feature_psi_matrix_pure(reference_path, live_features_dir)
        toolbox = CopilotToolbox(
            bundle=bundle,
            cohort_df=cohort_df,
            X_test=X_test,
            y_test=y_test,
            explainer=explainer,
            drift_df=drift_df,
            feature_psi_df=feature_psi_df,
        )
        service = CopilotService(toolbox=toolbox)
    except _COPILOT_INIT_ERRORS as exc:
        logger.error("Failed to initialize CopilotService from %s: %s", data_dir, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Copilot service unavailable: {exc}",
        )

    app.state.copilot_service = service
    return service


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Check service liveness and model metadata",
)
def health_check() -> HealthResponse:
    """Return service liveness status, active model algorithm, optimal decision cutoff, and metadata.

    This endpoint is a lightweight liveness probe that always returns 200 OK without triggering artifact reload.
    """
    bundle = getattr(app.state, "bundle", None)
    if bundle is not None:
        meta = bundle.metadata
        algo = meta.algorithm or bundle.model.__class__.__name__
        thresh = meta.optimal_threshold if meta.optimal_threshold > 0 else 0.50
        roc_auc = meta.holdout_roc_auc
        pr_auc = meta.holdout_pr_auc
        timestamp = meta.timestamp
        feats = len(meta.features) if meta.features else 27
    else:
        algo = "unloaded"
        thresh = 0.50
        roc_auc = 0.0
        pr_auc = 0.0
        timestamp = "unloaded"
        feats = 27

    return HealthResponse(
        status="healthy",
        algorithm=algo,
        model_algorithm=algo,
        optimal_threshold=thresh,
        holdout_roc_auc=roc_auc,
        holdout_pr_auc=pr_auc,
        model_timestamp=timestamp,
        feature_count=feats,
    )


@app.get(
    "/ready",
    tags=["System"],
    summary="Check service readiness",
)
def ready_check() -> dict[str, Any]:
    """Readiness probe returning 200 OK if model bundle is loaded and ready to serve inference; 503 otherwise."""
    bundle = getattr(app.state, "bundle", None)
    if bundle is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model artifact is not loaded or unavailable.",
        )
    meta = bundle.metadata
    algo = meta.algorithm or bundle.model.__class__.__name__
    return {
        "status": "ready",
        "algorithm": algo,
        "optimal_threshold": meta.optimal_threshold if meta.optimal_threshold > 0 else 0.50,
    }


@app.post(
    "/predict",
    response_model=SinglePredictionResponse,
    tags=["Inference"],
    summary="Score churn risk for a single customer",
)
def predict_churn(request: CustomerPredictionRequest) -> SinglePredictionResponse:
    """Predict churn probability and operational risk tier for a single customer.

    Accepts either raw customer profile fields (CRM attributes) or preprocessed 27 numeric feature vectors.
    Decision threshold applied: Cost-Optimal Cutoff dynamically loaded from ``metadata.optimal_threshold``.
    """
    bundle = get_model_bundle()
    try:
        df = resolve_to_dataframe(request)
    except _INPUT_RESOLUTION_ERRORS as exc:
        logger.warning("Validation failed resolving single prediction input: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Failed to resolve customer input to feature vector: {exc}",
        )

    risk_pred = bundle.predict_risk(df)

    prob = float(risk_pred.probabilities[0])
    pred = int(risk_pred.predictions[0])
    tier = risk_pred.risk_tiers[0]
    threshold = float(risk_pred.threshold_applied)

    return SinglePredictionResponse(
        churn_probability=round(prob, 4),
        churn_prediction=pred,
        risk_tier=tier,
        threshold_applied=threshold,
        model_algorithm=bundle.metadata.algorithm or bundle.model.__class__.__name__,
    )


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    tags=["Inference"],
    summary="Bulk churn risk scoring for multiple customers",
)
def predict_churn_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
    """Score churn probability and operational risk tiers for a list of up to 1,000 customers in bulk."""
    bundle = get_model_bundle()
    try:
        batch_df = encode_batch_profiles(request.items)
    except _INPUT_RESOLUTION_ERRORS as exc:
        logger.warning("Validation failed resolving batch prediction input: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Failed to resolve batch input to feature matrix: {exc}",
        )

    risk_pred = bundle.predict_risk(batch_df)

    items: list[BatchPredictionItem] = []
    for i, (prob, pred, tier) in enumerate(
        zip(risk_pred.probabilities, risk_pred.predictions, risk_pred.risk_tiers)
    ):
        raw_item = request.items[i]
        cust_id = None
        if isinstance(raw_item, dict):
            cust_id = raw_item.get("customer_id") or raw_item.get("CustomerID")
        elif hasattr(raw_item, "customer_id") and getattr(raw_item, "customer_id", None) is not None:
            cust_id = getattr(raw_item, "customer_id", None)
        elif hasattr(raw_item, "profile") and getattr(raw_item, "profile", None) is not None:
            cust_id = getattr(raw_item.profile, "customer_id", None)
        elif hasattr(raw_item, "vector") and getattr(raw_item, "vector", None) is not None:
            cust_id = getattr(raw_item.vector, "customer_id", None)

        items.append(
            BatchPredictionItem(
                customer_id=str(cust_id) if cust_id is not None else None,
                churn_probability=round(float(prob), 4),
                churn_prediction=int(pred),
                risk_tier=tier,
            )
        )

    return BatchPredictionResponse(
        predictions=items,
        count=len(items),
        threshold_applied=float(risk_pred.threshold_applied),
        model_algorithm=bundle.metadata.algorithm or bundle.model.__class__.__name__,
    )


@app.post(
    "/explain",
    response_model=CustomerExplainResponse,
    tags=["Explainability"],
    summary="Real-time SHAP explanation for frontline customer triage",
)
def explain_customer(request: CustomerPredictionRequest) -> CustomerExplainResponse:
    """Compute local TreeExplainer Shapley values and signed parent feature attributions for a customer.

    Returns:
        * churn_probability: Model predicted risk probability.
        * base_value: Expected value baseline.
        * risk_drivers: Factors increasing churn probability (+) sorted by magnitude.
        * protective_factors: Factors protecting against churn (-) sorted by magnitude.
        * top_risk_driver & top_protective_factor: Primary drivers for retention outreach.
    """
    start_time = time.perf_counter()
    bundle = get_model_bundle()
    try:
        df = resolve_to_dataframe(request)
    except _INPUT_RESOLUTION_ERRORS as exc:
        logger.warning("Validation failed resolving explain request input: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Failed to resolve customer input to feature vector: {exc}",
        )

    explainer = get_explainer(bundle)
    try:
        explanation = explain_customer_instance(
            model=bundle.model,
            customer_features=df,
            feature_names=MODEL_FEATURE_NAMES,
            explainer=explainer,
        )
    except _SHAP_EXPLAIN_ERRORS as exc:
        logger.error("Error computing SHAP explanation: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error computing SHAP explanation: {exc}",
        )

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    logger.info(
        "Computed customer explainability in %.2f ms (attribution_method: %s)",
        elapsed_ms,
        explanation.attribution_method,
    )

    risk_drivers = [
        DriverContribution(parent_feature=p, shap_impact=val)
        for p, val in explanation.risk_drivers
    ]
    protective_factors = [
        DriverContribution(parent_feature=p, shap_impact=val)
        for p, val in explanation.protective_factors
    ]

    top_risk = risk_drivers[0].parent_feature if risk_drivers else None
    top_prot = protective_factors[0].parent_feature if protective_factors else None

    return CustomerExplainResponse(
        churn_probability=round(explanation.churn_probability, 4),
        base_value=round(explanation.base_value, 4),
        risk_drivers=risk_drivers,
        protective_factors=protective_factors,
        top_risk_driver=top_risk,
        top_protective_factor=top_prot,
        attribution_method=explanation.attribution_method,
    )


@app.post(
    "/chat",
    response_model=ChatResponse,
    tags=["Copilot"],
    summary="Stateless Operations & Retention Copilot turn",
)
def chat_with_copilot(request: ChatRequest) -> ChatResponse:
    """Execute one stateless Operations & Retention Copilot turn with grounded read-only tools.

    Always returns HTTP 200 (with ``provider_used="unavailable"`` when cloud LLM providers are
    unconfigured or unreachable) so callers never receive an unhandled 500 on provider outages.
    """
    service = get_copilot_service()
    return service.chat(request)

