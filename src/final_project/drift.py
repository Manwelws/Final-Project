"""Drift detection and adaptive sample weighting routines."""

from typing import Any
import numpy as np
import pandas as pd


def calculate_psi(
    reference: np.ndarray | pd.Series,
    current: np.ndarray | pd.Series,
    num_bins: int = 10,
    epsilon: float = 1e-4,
) -> float:
    """Calculate PSI using reference-defined bins, including missing-value drift.

    Numeric features are binned using reference quantiles. Missing values are
    treated as an additional bucket so a change in null rate is not silently
    discarded. Constant reference features receive dedicated lower/equal/upper
    buckets, allowing a shift away from the constant value to be detected.

    Common interpretation: <0.10 stable, 0.10-0.25 moderate, >=0.25 significant.
    """
    if num_bins < 1:
        raise ValueError("num_bins must be >= 1")
    if epsilon <= 0:
        raise ValueError("epsilon must be > 0")

    ref_arr = np.asarray(reference, dtype=float).reshape(-1)
    curr_arr = np.asarray(current, dtype=float).reshape(-1)
    if ref_arr.size == 0 or curr_arr.size == 0:
        return 0.0

    ref_missing = ~np.isfinite(ref_arr)
    curr_missing = ~np.isfinite(curr_arr)
    ref_values = ref_arr[~ref_missing]
    curr_values = curr_arr[~curr_missing]

    # Keep a final bucket for missing values, even when one side has none.
    if ref_values.size == 0:
        n_numeric_bins = 1
        ref_counts = np.array([0.0])
        curr_counts = np.array([float(curr_values.size)])
    else:
        quantiles = np.linspace(0, 100, num_bins + 1)
        edges = np.unique(np.percentile(ref_values, quantiles))
        if edges.size == 1:
            value = float(edges[0])
            tolerance = max(abs(value) * 1e-6, 1e-6)
            edges = np.array(
                [-np.inf, value - tolerance, value + tolerance, np.inf],
                dtype=float,
            )
        elif edges.size == 2:
            midpoint = float(edges.mean())
            edges = np.array([-np.inf, midpoint, np.inf], dtype=float)
        else:
            # Quantile edges may collapse for low-cardinality features. Unique
            # edges are sufficient; infinite outer bounds capture unseen values.
            edges = edges.astype(float)
        if edges.size > 2:
            edges[0] = -np.inf
            edges[-1] = np.inf
        ref_counts, _ = np.histogram(ref_values, bins=edges)
        curr_counts, _ = np.histogram(curr_values, bins=edges)
        n_numeric_bins = len(ref_counts)

    ref_counts = np.append(ref_counts.astype(float), float(ref_missing.sum()))
    curr_counts = np.append(curr_counts.astype(float), float(curr_missing.sum()))
    n_bins = n_numeric_bins + 1
    p_ref = (ref_counts + epsilon) / (len(ref_arr) + epsilon * n_bins)
    q_curr = (curr_counts + epsilon) / (len(curr_arr) + epsilon * n_bins)
    psi_val = np.sum((q_curr - p_ref) * np.log(q_curr / p_ref))
    return float(max(0.0, psi_val))


def compute_dataset_psi(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    features: list[str] | None = None,
    num_bins: int = 10,
) -> dict[str, Any]:
    """Compute Population Stability Index across features in a dataset."""
    if features is None:
        features = [c for c in reference_df.columns if c in current_df.columns]

    feature_psi: dict[str, float] = {}
    for feat in features:
        ref_vals = reference_df[feat].to_numpy()
        curr_vals = current_df[feat].to_numpy()
        feature_psi[feat] = calculate_psi(ref_vals, curr_vals, num_bins=num_bins)

    vals = list(feature_psi.values())
    mean_psi = float(np.mean(vals)) if vals else 0.0
    max_psi = float(np.max(vals)) if vals else 0.0

    return {
        "mean_psi": mean_psi,
        "max_psi": max_psi,
        "feature_psi": feature_psi,
    }


def compute_exponential_sample_weights(
    current_week: int,
    available_weeks: pd.Series | np.ndarray,
    decay_rate: float = 0.85,
) -> np.ndarray:
    """Compute exponential sample weights for retraining: decay_rate ** weeks_old."""
    weeks_arr = np.asarray(available_weeks, dtype=float)
    weeks_old = np.maximum(0.0, float(current_week) - weeks_arr)
    weights = decay_rate ** weeks_old
    return np.asarray(weights, dtype=float)
