"""Model interpretability module using SHAP TreeExplainer with feature grouping."""

from dataclasses import dataclass, field
import logging
from pathlib import Path
from typing import Any
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split

from final_project.data import load_features_and_target

logger = logging.getLogger(__name__)

KNOWN_PARENTS = [
    "Contract",
    "Internet Service",
    "Payment Method",
    "Online Security",
    "Online Backup",
    "Device Protection",
    "Tech Support",
    "Streaming TV",
    "Streaming Movies",
    "Multiple Lines",
    "Phone Service",
    "Gender",
    "Partner",
    "Dependents",
    "Paperless Billing",
]

DRIVER_LABELS: dict[str, str] = {
    "Tenure Months": "Short customer tenure",
    "Monthly Charges": "High monthly charges",
    "Total Charges": "High total charges",
    "Contract": "Month-to-month contract",
    "Internet Service": "Fiber-optic internet service",
    "Payment Method": "Electronic-check payment method",
    "Paperless Billing": "Paperless billing",
    "Online Security": "Lack of online security",
    "Online Backup": "Lack of online backup",
    "Device Protection": "Lack of device protection",
    "Tech Support": "Lack of tech support",
    "Streaming TV": "Streaming TV usage",
    "Streaming Movies": "Streaming movie usage",
    "Multiple Lines": "Multiple phone lines",
    "Phone Service": "Phone service",
    "Gender": "Gender",
    "Partner": "Partner status",
    "Dependents": "Dependents status",
    "CLTV": "Customer lifetime value",
}


@dataclass(frozen=True)
class ExplanationResult:
    grouped_importance: pd.DataFrame
    generated_figures: list[Path]
    samples_explained: int


@dataclass(frozen=True)
class CustomerExplanation:
    churn_probability: float
    base_value: float
    risk_drivers: list[tuple[str, float]]  # Parent features pushing toward churn (+)
    protective_factors: list[tuple[str, float]]  # Parent features protecting against churn (-)
    raw_shap_values: dict[str, float]
    attribution_method: str = "exact"
    plain_language_drivers: list[str] = field(default_factory=list)


def group_shap_by_parent_features(
    shap_values: np.ndarray,
    feature_names: list[str],
) -> pd.DataFrame:
    """Aggregate one-hot dummy variable SHAP values into parent categorical features.

    Computes the sample-wise sum of absolute SHAP contributions across dummy columns,
    then averages across samples to produce an executive ranking of parent features.
    """
    if shap_values.ndim != 2:
        raise ValueError(f"Expected 2D shap_values array, got shape {shap_values.shape}")
    if shap_values.shape[1] != len(feature_names):
        raise ValueError(
            f"shap_values columns ({shap_values.shape[1]}) does not match feature_names length ({len(feature_names)})"
        )

    parent_map: dict[str, list[int]] = {}
    for idx, col in enumerate(feature_names):
        parent: str | None = None
        for kp in KNOWN_PARENTS:
            if col == kp or col.startswith(f"{kp}_"):
                parent = kp
                break
        if parent is None:
            if "_" in col:
                parent = col.split("_")[0]
            else:
                parent = col
        parent_map.setdefault(parent, []).append(idx)

    rows = []
    for parent, indices in parent_map.items():
        # Sample-wise sum of absolute SHAP values across child dummy features, then mean across samples
        parent_sample_contrib = np.sum(np.abs(shap_values[:, indices]), axis=1)
        mean_abs_val = float(np.mean(parent_sample_contrib))
        rows.append({
            "parent_feature": parent,
            "mean_abs_shap": mean_abs_val,
            "num_subfeatures": len(indices),
        })

    grouped_df = pd.DataFrame(rows).sort_values(by="mean_abs_shap", ascending=False).reset_index(drop=True)
    return grouped_df


def extract_tree_estimator(model: Any) -> Any:
    """Extract underlying tree estimator from pipelines or wrapped objects if needed."""
    if hasattr(model, "named_steps"):
        if "classifier" in model.named_steps:
            return model.named_steps["classifier"]
        return model.steps[-1][1]
    return model


def get_or_create_explainer(model: Any) -> Any:
    """Instantiate a reusable SHAP explainer instance for tree models if supported."""
    estimator = extract_tree_estimator(model)
    try:
        return shap.TreeExplainer(estimator)
    except Exception as exc:
        logger.debug(
            "TreeExplainer initialization not supported for %s: %s",
            estimator.__class__.__name__,
            exc,
        )
        return None


def _positive_class_index(model: Any, estimator: Any | None = None) -> int:
    """Return the column index of the positive (churn) class.

    Most sklearn classifiers expose sorted ``classes_`` (``[0, 1]``), but the index is
    resolved explicitly so models with reversed or boolean labels still explain churn.
    """
    classes = getattr(model, "classes_", None)
    if classes is None and estimator is not None:
        classes = getattr(estimator, "classes_", None)
    if classes is None:
        return 1

    values = list(classes)
    try:
        return values.index(1)
    except ValueError:
        pass
    if len(values) == 2:
        return 1
    raise ValueError(f"cannot locate positive churn class in classes_={values!r}")


def _validate_input_width(
    X: pd.DataFrame | np.ndarray,
    feature_names: list[str] | None,
    model: Any,
    estimator: Any,
) -> None:
    """Validate feature-name alignment and model input width before SHAP computation."""
    width = int(X.shape[1])
    if feature_names is not None and len(feature_names) != width:
        raise ValueError(
            f"feature_names length ({len(feature_names)}) does not match input width ({width})"
        )

    expected = getattr(estimator, "n_features_in_", None)
    if expected is None:
        expected = getattr(model, "n_features_in_", None)
    if expected is not None and int(expected) != width:
        raise ValueError(
            f"model expects {int(expected)} features but received {width}"
        )


def _extract_positive_class(exp: Any, positive_idx: int) -> tuple[np.ndarray, float, Any]:
    """Select the positive-class SHAP matrix, base value, and Explanation object."""
    values = np.asarray(exp.values)
    base_values = getattr(exp, "base_values", 0.0)

    if values.ndim == 3:
        exp_positive = exp[:, :, positive_idx]
        values = np.asarray(exp_positive.values)
        base_values = getattr(exp_positive, "base_values", base_values)
    else:
        exp_positive = exp

    base_array = np.asarray(base_values)
    if base_array.ndim == 0:
        base_val = float(base_array)
    elif base_array.ndim == 1:
        base_val = float(base_array[0])
    else:
        base_val = float(base_array[0, positive_idx]) if base_array.shape[-1] > positive_idx else float(base_array.flat[0])

    return values, base_val, exp_positive


def _compute_shap_matrix(
    model: Any,
    X: pd.DataFrame,
    explainer: Any | None = None,
) -> tuple[np.ndarray, float, Any, str]:
    """Compute SHAP values matrix, base value, Explanation object, and attribution method for any model.

    Returns:
        (shap_values, base_value, exp_obj, attribution_method)
    """
    estimator = extract_tree_estimator(model)
    feature_names = list(X.columns) if isinstance(X, pd.DataFrame) else None
    data_mat = X.to_numpy() if isinstance(X, pd.DataFrame) else np.array(X)
    _validate_input_width(X, feature_names, model, estimator)
    positive_idx = _positive_class_index(model, estimator)

    # 1. Try TreeExplainer (using passed explainer or creating one)
    if explainer is not None:
        try:
            exp = explainer(X)
            shap_values, base_val, exp_positive = _extract_positive_class(exp, positive_idx)
            return shap_values, base_val, exp_positive, "exact"
        except Exception as exc:
            logger.debug("Cached TreeExplainer invocation failed, trying fresh TreeExplainer: %s", exc)

    try:
        tree_explainer = shap.TreeExplainer(estimator)
        exp = tree_explainer(X)
        shap_values, base_val, exp_positive = _extract_positive_class(exp, positive_idx)
        return shap_values, base_val, exp_positive, "exact"
    except Exception as exc:
        logger.debug("TreeExplainer evaluation failed for %s: %s", estimator.__class__.__name__, exc)

    # 2. Linear models / Pipelines with LogisticRegression (exact linear attribution)
    clf = estimator
    scaler = None
    if hasattr(model, "named_steps"):
        clf = model.named_steps.get("classifier", estimator)
        scaler = model.named_steps.get("scaler", None)

    if hasattr(clf, "coef_"):
        if scaler is not None:
            X_scaled = scaler.transform(data_mat)
            ref_mean = np.zeros(data_mat.shape[1])
        else:
            X_scaled = data_mat
            ref_mean = np.mean(X_scaled, axis=0)

        coefs = np.asarray(clf.coef_[0])
        intercept = float(clf.intercept_[0]) if hasattr(clf, "intercept_") else 0.0
        if positive_idx == 0:
            coefs = -coefs
            intercept = -intercept
        shap_vals = (X_scaled - ref_mean) * coefs
        exp_obj = shap.Explanation(
            values=shap_vals,
            base_values=intercept,
            data=data_mat,
            feature_names=feature_names,
        )
        return shap_vals, intercept, exp_obj, "exact"

    # 3. Model-agnostic sensitivity / perturbation attribution for Ensembles / Neural Nets
    # Flagged explicitly as approximate attribution
    n_samples, n_feats = data_mat.shape
    baseline_prob = 0.5
    base_preds = np.full(n_samples, 0.5)
    if hasattr(model, "predict_proba"):
        base_preds = model.predict_proba(data_mat)[:, positive_idx]
        baseline_prob = float(np.mean(base_preds))

    shap_vals = np.zeros((n_samples, n_feats))
    for j in range(n_feats):
        X_perturbed = data_mat.copy()
        X_perturbed[:, j] = 0.0
        if hasattr(model, "predict_proba"):
            p_perturbed = model.predict_proba(X_perturbed)[:, positive_idx]
            shap_vals[:, j] = base_preds - p_perturbed

    exp_obj = shap.Explanation(
        values=shap_vals,
        base_values=baseline_prob,
        data=data_mat,
        feature_names=feature_names,
    )
    return shap_vals, baseline_prob, exp_obj, "approximate"


def run_explanation(
    data_dir: Path | str = "data/processed",
    model_path: Path | str = "models/model.joblib",
    output_dir: Path | str = "reports/figures",
    max_samples: int = 150,
    random_state: int = 42,
) -> ExplanationResult:
    """Compute exact TreeExplainer SHAP values and export diagnostic visualizations."""
    data_dir = Path(data_dir)
    model_path = Path(model_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found at {model_path}")

    model = joblib.load(model_path)
    estimator = extract_tree_estimator(model)

    X, y = load_features_and_target(data_dir=data_dir)

    # Use holdout test split for unbiased explainability
    if len(X) > 20:
        _, X_test, _, y_test = train_test_split(
            X, y, test_size=0.20, stratify=y, random_state=random_state
        )
    else:
        X_test, y_test = X, y

    # Sample for tractable SHAP compute while preserving class diversity
    sample_size = min(len(X_test), max_samples)
    if sample_size < len(X_test):
        X_sample, _, y_sample, _ = train_test_split(
            X_test,
            y_test,
            train_size=sample_size,
            stratify=y_test if y_test.nunique() > 1 else None,
            random_state=random_state,
        )
    else:
        X_sample, y_sample = X_test, y_test

    shap_matrix, _, exp_class1, _ = _compute_shap_matrix(model, X_sample)
    feature_names = list(X_sample.columns)

    grouped_df = group_shap_by_parent_features(shap_matrix, feature_names)

    generated_figures: list[Path] = []

    # 1. Grouped Mean Absolute SHAP horizontal bar plot
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    top_grouped = grouped_df.head(10).iloc[::-1]
    bars = ax.barh(
        top_grouped["parent_feature"],
        top_grouped["mean_abs_shap"],
        color="#2563eb",
        edgecolor="#1d4ed8",
        height=0.6,
    )
    ax.set_title("Global Feature Importance (Grouped by Parent Category)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Mean |SHAP Value| (Impact on Model Churn Output)", fontsize=11)
    ax.set_ylabel("Parent Feature", fontsize=11)
    ax.grid(axis="x", linestyle="--", alpha=0.5)

    # Add numeric labels to bars
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.3f}",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="semibold",
        )

    plt.tight_layout()
    grouped_fig_path = output_dir / "shap_summary_grouped.png"
    plt.savefig(grouped_fig_path)
    plt.close("all")
    generated_figures.append(grouped_fig_path)

    # 2. Detailed Beeswarm Plot across all individual features
    plt.figure(figsize=(10, 8), dpi=300)
    shap.plots.beeswarm(exp_class1, max_display=15, show=False)
    plt.title("Detailed SHAP Feature Impact (Beeswarm Summary)", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    detailed_fig_path = output_dir / "shap_summary_detailed.png"
    plt.savefig(detailed_fig_path, bbox_inches="tight")
    plt.close("all")
    generated_figures.append(detailed_fig_path)

    # 3. Dependence Plot: Monthly Charges
    if "Monthly Charges" in feature_names:
        plt.figure(figsize=(8, 6), dpi=300)
        shap.plots.scatter(exp_class1[:, "Monthly Charges"], show=False)
        plt.title("SHAP Dependence Plot: Monthly Charges", fontsize=12, fontweight="bold")
        plt.tight_layout()
        dep_mc_path = output_dir / "shap_dependence_monthly_charges.png"
        plt.savefig(dep_mc_path, bbox_inches="tight")
        plt.close("all")
        generated_figures.append(dep_mc_path)

    # 4. Dependence Plot: Tenure Months
    if "Tenure Months" in feature_names:
        plt.figure(figsize=(8, 6), dpi=300)
        shap.plots.scatter(exp_class1[:, "Tenure Months"], show=False)
        plt.title("SHAP Dependence Plot: Tenure Months", fontsize=12, fontweight="bold")
        plt.tight_layout()
        dep_tenure_path = output_dir / "shap_dependence_tenure.png"
        plt.savefig(dep_tenure_path, bbox_inches="tight")
        plt.close("all")
        generated_figures.append(dep_tenure_path)

    # 5. Local Waterfall Plot: Sample Churner (True positive or high risk)
    churner_indices = np.where(y_sample.to_numpy() == 1)[0]
    churner_idx = int(churner_indices[0]) if len(churner_indices) > 0 else 0

    plt.figure(figsize=(9, 6), dpi=300)
    shap.plots.waterfall(exp_class1[churner_idx], max_display=10, show=False)
    plt.title("Individual Risk Factors: Churned Customer", fontsize=12, fontweight="bold")
    plt.tight_layout()
    churner_fig_path = output_dir / "shap_waterfall_churner.png"
    plt.savefig(churner_fig_path, bbox_inches="tight")
    plt.close("all")
    generated_figures.append(churner_fig_path)

    # 6. Local Waterfall Plot: False Positive Customer (predicted churn, actually retained)
    y_arr = y_sample.to_numpy()
    positive_idx = _positive_class_index(model, estimator)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_sample)[:, positive_idx]
    elif hasattr(estimator, "predict_proba"):
        probs = estimator.predict_proba(X_sample.to_numpy())[:, positive_idx]
    else:
        probs = np.full(len(X_sample), 0.5)

    fp_indices = np.where((y_arr == 0) & (probs >= 0.50))[0]
    if len(fp_indices) == 0:
        retained_indices = np.where(y_arr == 0)[0]
        if len(retained_indices) > 0:
            fp_idx = int(retained_indices[np.argmax(probs[retained_indices])])
        else:
            fp_idx = 0
    else:
        fp_idx = int(fp_indices[0])

    plt.figure(figsize=(9, 6), dpi=300)
    shap.plots.waterfall(exp_class1[fp_idx], max_display=10, show=False)
    plt.title("Individual Risk Factors: False Positive (Predicted Churn, Actually Retained)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    retained_fig_path = output_dir / "shap_waterfall_retained.png"
    plt.savefig(retained_fig_path, bbox_inches="tight")
    plt.close("all")
    generated_figures.append(retained_fig_path)

    return ExplanationResult(
        grouped_importance=grouped_df,
        generated_figures=generated_figures,
        samples_explained=len(X_sample),
    )


def _describe_driver(parent: str, value: float) -> str:
    """Build a plain-language sentence for one signed parent-feature contribution."""
    label = DRIVER_LABELS.get(parent, parent)
    direction = "increases" if value > 0 else "reduces"
    return f"{label} {direction} churn risk (SHAP {value:+.3f})"


def explain_customer_instance(
    model: Any,
    customer_features: pd.DataFrame | pd.Series | np.ndarray,
    feature_names: list[str] | None = None,
    explainer: Any | None = None,
    *,
    top_k: int | None = None,
) -> CustomerExplanation:
    """Compute local TreeExplainer attribution with signed parent feature aggregation for a single customer.

    Args:
        model: Fitted classifier or pipeline.
        customer_features: One customer row as a DataFrame, Series, or 1-D/2-D array.
        feature_names: Optional feature names; defaults to DataFrame columns or indices.
        explainer: Optional cached SHAP explainer from :func:`get_or_create_explainer`.
        top_k: Optional cap on returned risk drivers and protective factors. Raw SHAP
            values are always returned for every input feature.

    Raises:
        ValueError: If more than one row is supplied, feature names do not align with
            the model input width, or ``top_k`` is not a positive integer.
    """
    if top_k is not None and (
        isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0
    ):
        raise ValueError(f"top_k must be a positive integer or None, got {top_k!r}")

    # Normalize customer_features into 1-row DataFrame
    if isinstance(customer_features, pd.DataFrame):
        if len(customer_features) != 1:
            raise ValueError(f"Expected single customer row in customer_features, got {len(customer_features)} rows")
        df = customer_features.copy()
        if feature_names is None:
            feature_names = list(df.columns)
        else:
            missing = [name for name in feature_names if name not in df.columns]
            if missing:
                raise ValueError(f"customer_features is missing features: {missing}")
            df = df[feature_names]
    elif isinstance(customer_features, pd.Series):
        if feature_names is None:
            feature_names = list(customer_features.index)
        elif len(feature_names) != len(customer_features):
            raise ValueError(
                f"feature_names length ({len(feature_names)}) does not match "
                f"customer features ({len(customer_features)})"
            )
        df = pd.DataFrame([customer_features.values], columns=feature_names)
    elif isinstance(customer_features, np.ndarray):
        arr = customer_features
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        elif arr.shape[0] != 1:
            raise ValueError(f"Expected single customer row in numpy array, got shape {arr.shape}")
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(arr.shape[1])]
        elif len(feature_names) != arr.shape[1]:
            raise ValueError(
                f"feature_names length ({len(feature_names)}) does not match "
                f"numpy input width ({arr.shape[1]})"
            )
        df = pd.DataFrame(arr, columns=feature_names)
    else:
        raise TypeError(f"Unsupported customer_features type: {type(customer_features)}")

    if feature_names is None:
        feature_names = list(df.columns)
    estimator = extract_tree_estimator(model)
    _validate_input_width(df, feature_names, model, estimator)
    positive_idx = _positive_class_index(model, estimator)

    # Compute probability prediction
    if hasattr(model, "predict_proba"):
        churn_prob = float(model.predict_proba(df)[:, positive_idx][0])
    elif hasattr(estimator, "predict_proba"):
        churn_prob = float(estimator.predict_proba(df.to_numpy())[:, positive_idx][0])
    else:
        churn_prob = 0.0

    shap_matrix, base_val, _, method = _compute_shap_matrix(model, df, explainer=explainer)
    shap_vals = shap_matrix[0]

    raw_shap_values = {
        feat: float(shap_vals[i]) for i, feat in enumerate(feature_names)
    }

    # Map features to parents
    parent_map: dict[str, list[int]] = {}
    for idx, col in enumerate(feature_names):
        parent: str | None = None
        for kp in KNOWN_PARENTS:
            if col == kp or col.startswith(f"{kp}_"):
                parent = kp
                break
        if parent is None:
            if "_" in col:
                parent = col.split("_")[0]
            else:
                parent = col
        parent_map.setdefault(parent, []).append(idx)

    risk_drivers: list[tuple[str, float]] = []
    protective_factors: list[tuple[str, float]] = []

    for parent, indices in parent_map.items():
        net_signed_shap = float(np.sum(shap_vals[indices]))
        if net_signed_shap > 0:
            risk_drivers.append((parent, round(net_signed_shap, 4)))
        elif net_signed_shap < 0:
            protective_factors.append((parent, round(net_signed_shap, 4)))

    # Sort risk drivers descending (highest positive push towards churn first)
    risk_drivers.sort(key=lambda x: x[1], reverse=True)
    # Sort protective factors ascending (most negative push away from churn first)
    protective_factors.sort(key=lambda x: x[1])

    if top_k is not None:
        risk_drivers = risk_drivers[:top_k]
        protective_factors = protective_factors[:top_k]

    plain_language_drivers = [
        _describe_driver(parent, value) for parent, value in risk_drivers
    ] + [
        _describe_driver(parent, value) for parent, value in protective_factors
    ]

    return CustomerExplanation(
        churn_probability=churn_prob,
        base_value=base_val,
        risk_drivers=risk_drivers,
        protective_factors=protective_factors,
        raw_shap_values=raw_shap_values,
        attribution_method=method,
        plain_language_drivers=plain_language_drivers,
    )

