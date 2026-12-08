"""Reporting and visualization adapters for evaluation reports and diagnostic plots."""

from __future__ import annotations

import csv
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
)
from sklearn.calibration import calibration_curve

from final_project.domain.cost import CostMatrix


@dataclass(frozen=True)
class EvaluationContext:
    """Typed context metadata passed from evaluation into report rendering."""

    algorithm: str = ""
    balanced: bool | None = None
    train_samples: int | None = None
    val_samples: int | None = None


def _utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _as_bool(value: Any) -> bool:
    """Coerce a scalar or string to a boolean, rejecting ambiguous values."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes"}:
            return True
        if normalized in {"false", "0", "no"}:
            return False
    raise ValueError(f"cannot interpret {value!r} as a boolean")


def _as_bool_or_none(value: Any) -> bool | None:
    """Coerce an optional boolean-like value, treating blanks and ``None`` as missing."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return _as_bool(value)


def _as_float_or_none(value: Any) -> float | None:
    """Coerce an optional numeric value, treating blanks and ``None`` as missing."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return float(value)


def _as_int_or_none(value: Any) -> int | None:
    """Coerce an optional integer value, treating blanks and ``None`` as missing."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return int(value)


@dataclass(frozen=True)
class WeeklyReport:
    """Structured weekly monitoring report derived from simulator artifacts.

    The required fields mirror the columns emitted in ``data/drift/drift_metrics.csv``.
    Optional fields are filled from ``models/retrained/week_N/metrics.json`` when that
    artifact exists. ``schema_version`` and ``generated_at`` make persisted reports
    self-describing and safely round-trippable.
    """

    SCHEMA_VERSION = "1.0"

    week: int
    n_labeled: int
    psi_mean: float
    psi_max: float
    psi_status: str
    retrained: bool
    trigger_reason: str
    schema_version: str = SCHEMA_VERSION
    generated_at: str = field(default_factory=_utc_now_iso)
    never_retrain_auc_reference: float | None = None
    retrain_model_auc_recent: float | None = None
    best_retrain_auc: float | None = None
    auc_on_static_reference: float | None = None
    sample_decay_rate: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of this report."""
        return {
            "schema_version": self.schema_version,
            "generated_at": self.generated_at,
            "week": self.week,
            "n_labeled": self.n_labeled,
            "psi_mean": self.psi_mean,
            "psi_max": self.psi_max,
            "psi_status": self.psi_status,
            "never_retrain_auc_reference": self.never_retrain_auc_reference,
            "retrain_model_auc_recent": self.retrain_model_auc_recent,
            "retrained": self.retrained,
            "trigger_reason": self.trigger_reason,
            "best_retrain_auc": self.best_retrain_auc,
            "auc_on_static_reference": self.auc_on_static_reference,
            "sample_decay_rate": self.sample_decay_rate,
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        """Serialize this report to JSON."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WeeklyReport:
        """Build a report from a mapping, validating required weekly fields."""
        try:
            week = int(data["week"])
        except KeyError as exc:
            raise ValueError("weekly report is missing required field 'week'") from exc
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid weekly report week: {data.get('week')!r}") from exc

        return cls(
            week=week,
            n_labeled=int(data.get("n_labeled", 0) or 0),
            psi_mean=float(data.get("psi_mean", 0.0) or 0.0),
            psi_max=float(data.get("psi_max", 0.0) or 0.0),
            psi_status=str(data.get("psi_status", "") or ""),
            retrained=_as_bool(data.get("retrained", False)),
            trigger_reason=str(data.get("trigger_reason", "") or ""),
            schema_version=str(data.get("schema_version", cls.SCHEMA_VERSION)),
            generated_at=str(data.get("generated_at") or _utc_now_iso()),
            never_retrain_auc_reference=_as_float_or_none(
                data.get("never_retrain_auc_reference")
            ),
            retrain_model_auc_recent=_as_float_or_none(data.get("retrain_model_auc_recent")),
            best_retrain_auc=_as_float_or_none(data.get("best_retrain_auc")),
            auc_on_static_reference=_as_float_or_none(data.get("auc_on_static_reference")),
            sample_decay_rate=_as_float_or_none(data.get("sample_decay_rate")),
        )

    @classmethod
    def from_json(cls, payload: str) -> WeeklyReport:
        """Deserialize a report from JSON produced by :meth:`to_json`."""
        data = json.loads(payload)
        if not isinstance(data, Mapping):
            raise ValueError("weekly report JSON must decode to an object")
        return cls.from_dict(data)

    @classmethod
    def from_drift_row(
        cls,
        row: Mapping[str, Any],
        *,
        metrics: Mapping[str, Any] | None = None,
        generated_at: str | None = None,
    ) -> WeeklyReport:
        """Build a report from one ``drift_metrics.csv`` row.

        ``metrics`` may contain the matching ``models/retrained/week_N/metrics.json``
        payload; values in ``row`` take precedence when both are present.
        """
        metrics = metrics or {}
        row_schema_version = row.get("schema_version") or cls.SCHEMA_VERSION
        row_generated_at = row.get("generated_at") or generated_at or _utc_now_iso()

        never_retrain = _as_float_or_none(row.get("never_retrain_auc_reference"))
        if never_retrain is None:
            never_retrain = _as_float_or_none(metrics.get("never_retrain_auc_reference"))

        retrain_recent = _as_float_or_none(row.get("retrain_model_auc_recent"))
        if retrain_recent is None:
            retrain_recent = _as_float_or_none(metrics.get("auc_on_recent_live"))

        return cls(
            week=int(row["week"]),
            n_labeled=int(row.get("n_labeled", 0) or 0),
            psi_mean=float(row.get("psi_mean", 0.0) or 0.0),
            psi_max=float(row.get("psi_max", 0.0) or 0.0),
            psi_status=str(row.get("psi_status", "") or ""),
            retrained=_as_bool(row.get("retrained", False)),
            trigger_reason=str(row.get("trigger_reason", "") or ""),
            schema_version=str(row_schema_version),
            generated_at=str(row_generated_at),
            never_retrain_auc_reference=never_retrain,
            retrain_model_auc_recent=retrain_recent,
            best_retrain_auc=_as_float_or_none(row.get("best_retrain_auc")),
            auc_on_static_reference=_as_float_or_none(
                metrics.get("auc_on_static_reference")
            ),
            sample_decay_rate=_as_float_or_none(metrics.get("sample_decay_rate")),
        )


@dataclass(frozen=True)
class PipelineReport:
    """Structured report for one training pipeline run plus its weekly monitoring trail."""

    SCHEMA_VERSION = "1.0"

    pipeline_timestamp: str
    algorithm: str
    schema_version: str = SCHEMA_VERSION
    generated_at: str = field(default_factory=_utc_now_iso)
    balanced: bool | None = None
    optimal_threshold: float | None = None
    cv_auc_mean: float | None = None
    cv_auc_std: float | None = None
    train_samples: int | None = None
    test_samples: int | None = None
    feature_count: int | None = None
    model_sha256: str | None = None
    weeks: list[WeeklyReport] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of this report."""
        return {
            "schema_version": self.schema_version,
            "generated_at": self.generated_at,
            "pipeline_timestamp": self.pipeline_timestamp,
            "algorithm": self.algorithm,
            "balanced": self.balanced,
            "optimal_threshold": self.optimal_threshold,
            "cv_auc_mean": self.cv_auc_mean,
            "cv_auc_std": self.cv_auc_std,
            "train_samples": self.train_samples,
            "test_samples": self.test_samples,
            "feature_count": self.feature_count,
            "model_sha256": self.model_sha256,
            "weeks": [week.to_dict() for week in self.weeks],
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        """Serialize this report to JSON."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PipelineReport:
        """Build a pipeline report from a mapping of metadata and weekly reports."""
        weeks_payload = data.get("weeks", []) or []
        weeks: list[WeeklyReport] = []
        for item in weeks_payload:
            if isinstance(item, WeeklyReport):
                weeks.append(item)
            elif isinstance(item, Mapping):
                weeks.append(WeeklyReport.from_dict(item))
            else:
                raise TypeError(f"unsupported weekly report entry: {type(item).__name__}")

        return cls(
            pipeline_timestamp=str(data.get("pipeline_timestamp", "") or ""),
            algorithm=str(data.get("algorithm", "") or ""),
            schema_version=str(data.get("schema_version", cls.SCHEMA_VERSION)),
            generated_at=str(data.get("generated_at") or _utc_now_iso()),
            balanced=_as_bool_or_none(data.get("balanced")),
            optimal_threshold=_as_float_or_none(data.get("optimal_threshold")),
            cv_auc_mean=_as_float_or_none(data.get("cv_auc_mean")),
            cv_auc_std=_as_float_or_none(data.get("cv_auc_std")),
            train_samples=_as_int_or_none(data.get("train_samples")),
            test_samples=_as_int_or_none(data.get("test_samples")),
            feature_count=_as_int_or_none(data.get("feature_count")),
            model_sha256=(
                str(data["model_sha256"]) if data.get("model_sha256") is not None else None
            ),
            weeks=weeks,
        )

    @classmethod
    def from_json(cls, payload: str) -> PipelineReport:
        """Deserialize a pipeline report from JSON produced by :meth:`to_json`."""
        data = json.loads(payload)
        if not isinstance(data, Mapping):
            raise ValueError("pipeline report JSON must decode to an object")
        return cls.from_dict(data)

    @classmethod
    def from_artifacts(
        cls,
        metadata_path: Path | str,
        drift_metrics_path: Path | str,
        *,
        retrained_metrics_dir: Path | str | None = None,
        generated_at: str | None = None,
    ) -> PipelineReport:
        """Assemble a pipeline report from committed metadata and simulator outputs."""
        metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        if not isinstance(metadata, Mapping):
            raise ValueError("pipeline metadata JSON must decode to an object")

        weeks = load_weekly_reports(
            drift_metrics_path,
            retrained_metrics_dir=retrained_metrics_dir,
            generated_at=generated_at,
        )
        return cls(
            pipeline_timestamp=str(metadata.get("timestamp", "") or ""),
            algorithm=str(metadata.get("algorithm", "") or ""),
            generated_at=generated_at or _utc_now_iso(),
            balanced=_as_bool_or_none(metadata.get("balanced")),
            optimal_threshold=_as_float_or_none(metadata.get("optimal_threshold")),
            cv_auc_mean=_as_float_or_none(metadata.get("cv_auc_mean")),
            cv_auc_std=_as_float_or_none(metadata.get("cv_auc_std")),
            train_samples=_as_int_or_none(metadata.get("train_samples")),
            test_samples=_as_int_or_none(metadata.get("test_samples")),
            feature_count=_as_int_or_none(metadata.get("feature_count")),
            model_sha256=(
                str(metadata["model_sha256"])
                if metadata.get("model_sha256") is not None
                else None
            ),
            weeks=weeks,
        )


def load_weekly_reports(
    drift_metrics_path: Path | str,
    *,
    retrained_metrics_dir: Path | str | None = None,
    generated_at: str | None = None,
) -> list[WeeklyReport]:
    """Read ``drift_metrics.csv`` and optionally merge per-week retraining metrics.

    Args:
        drift_metrics_path: CSV written by the simulation runner.
        retrained_metrics_dir: Directory containing ``week_N/metrics.json`` folders.
        generated_at: Optional shared timestamp for every weekly report.
    """
    path = Path(drift_metrics_path)
    metrics_root = Path(retrained_metrics_dir) if retrained_metrics_dir is not None else None
    stamp = generated_at or _utc_now_iso()

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        reports: list[WeeklyReport] = []
        for row in reader:
            if not row.get("week"):
                continue
            week = int(row["week"])
            metrics: Mapping[str, Any] = {}
            if metrics_root is not None:
                metrics_file = metrics_root / f"week_{week}" / "metrics.json"
                if metrics_file.exists():
                    payload = json.loads(metrics_file.read_text(encoding="utf-8"))
                    if isinstance(payload, Mapping):
                        metrics = payload
            reports.append(
                WeeklyReport.from_drift_row(
                    row,
                    metrics=metrics,
                    generated_at=stamp,
                )
            )
    return reports


_SHAP_FIGURES: tuple[tuple[str, str], ...] = (
    ("SHAP Grouped Importance Summary", "shap_summary_grouped.png"),
    ("SHAP Detailed Beeswarm Summary", "shap_summary_detailed.png"),
    ("SHAP Dependence (Monthly Charges)", "shap_dependence_monthly_charges.png"),
    ("SHAP Dependence (Tenure Months)", "shap_dependence_tenure.png"),
    ("SHAP Local Waterfall (Churned Customer)", "shap_waterfall_churner.png"),
    ("SHAP Local Waterfall (Retained / False Positive Customer)", "shap_waterfall_retained.png"),
)


def render_evaluation_plots(
    y_true: np.ndarray | Any = None,
    y_probs: np.ndarray | None = None,
    opt_result: Any = None,
    roc_auc: float | None = None,
    pr_auc: float | None = None,
    brier_score: float | None = None,
    figures_dir: Path | str | None = None,
    *,
    report: Any = None,
) -> list[str]:
    """Generate and save publication-quality diagnostic plots.

    Accepts either an EvaluationReport directly (via report or first argument),
    or individual metric parameters for backwards compatibility.
    """
    # Check if first arg is an EvaluationReport
    if report is None and hasattr(y_true, "optimization") and hasattr(y_true, "roc_auc"):
        report = y_true
        if figures_dir is None and y_probs is not None:
            figures_dir = y_probs

    if report is not None:
        y_true = report.y_true
        y_probs = report.y_probs
        opt_result = report.optimization
        roc_auc = report.roc_auc
        pr_auc = report.pr_auc
        brier_score = report.brier_score

    if figures_dir is None:
        raise ValueError("figures_dir must be specified")

    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_files = []

    # 1. ROC Curve
    fig, ax = plt.subplots(figsize=(6, 5))
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    ax.plot(fpr, tpr, color="#1f77b4", lw=2, label=f"ROC Curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Receiver Operating Characteristic (Holdout Test)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    roc_path = out_dir / "roc_curve.png"
    fig.tight_layout()
    fig.savefig(roc_path, dpi=150)
    plt.close(fig)
    plot_files.append(str(roc_path))

    # 2. PR Curve
    fig, ax = plt.subplots(figsize=(6, 5))
    precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_probs)
    baseline_rate = float(np.mean(y_true))
    ax.plot(recall_vals, precision_vals, color="#2ca02c", lw=2, label=f"PR Curve (AUC = {pr_auc:.4f})")
    ax.axhline(baseline_rate, color="gray", lw=1, linestyle="--", label=f"Baseline ({baseline_rate:.2%})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve (Holdout Test)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    pr_path = out_dir / "pr_curve.png"
    fig.tight_layout()
    fig.savefig(pr_path, dpi=150)
    plt.close(fig)
    plot_files.append(str(pr_path))

    # 3. Calibration Curve
    fig, ax = plt.subplots(figsize=(6, 5))
    prob_true, prob_pred = calibration_curve(y_true, y_probs, n_bins=10)
    ax.plot(prob_pred, prob_true, marker="s", color="#d62728", lw=2, label=f"Model (Brier = {brier_score:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--", label="Perfect Calibration")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title("Probability Calibration Curve (Reliability Diagram)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    calib_path = out_dir / "calibration_curve.png"
    fig.tight_layout()
    fig.savefig(calib_path, dpi=150)
    plt.close(fig)
    plot_files.append(str(calib_path))

    # 4. Cost Curve Across Thresholds
    fig, ax = plt.subplots(figsize=(7, 5))
    thresh_vals = [m.threshold for m in opt_result.thresholds_evaluated]
    cost_vals = [m.cost for m in opt_result.thresholds_evaluated]
    ax.plot(thresh_vals, cost_vals, color="#9467bd", lw=2, label="Expected Business Loss ($)")
    ax.axvline(
        opt_result.cost_optimal_threshold,
        color="red",
        linestyle="--",
        label=f"Optimal ({opt_result.cost_optimal_threshold:.2f}, ${opt_result.cost_at_optimal:,.0f})",
    )
    ax.axvline(0.50, color="gray", linestyle=":", label=f"Default 0.50 (${opt_result.cost_at_default:,.0f})")
    ax.set_xlabel("Classification Decision Threshold")
    ax.set_ylabel("Total Financial Loss ($)")
    cost_matrix = getattr(report, "cost_matrix", None) or getattr(opt_result, "cost_matrix", None) or CostMatrix(cost_fn=200.0, cost_fp=20.0)
    ax.set_title(f"Business Cost-Utility Optimization Curve ($C_{{FN}}=${cost_matrix.cost_fn:,.0f}, $C_{{FP}}=${cost_matrix.cost_fp:,.0f})")
    ax.legend()
    ax.grid(alpha=0.3)
    cost_path = out_dir / "cost_curve.png"
    fig.tight_layout()
    fig.savefig(cost_path, dpi=150)
    plt.close(fig)
    plot_files.append(str(cost_path))

    # 5. Confusion Matrices Comparison
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    configs = [
        ("Default (0.50)", opt_result.default_metrics),
        (f"Max F1 ({opt_result.f1_optimal_threshold:.2f})", opt_result.f1_optimal_metrics),
        (f"Cost-Optimal ({opt_result.cost_optimal_threshold:.2f})", opt_result.cost_optimal_metrics),
    ]
    for ax, (title, m) in zip(axes, configs):
        matrix = np.array([[m.tn, m.fp], [m.fn, m.tp]])
        ax.matshow(matrix, cmap="Blues", alpha=0.8)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{matrix[i, j]:,}", ha="center", va="center", color="black", fontsize=12)
        ax.set_title(title, pad=12, fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1], ["Retain", "Churn"])
        ax.set_yticks([0, 1], ["Retain", "Churn"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.tight_layout()
    cm_path = out_dir / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    plot_files.append(str(cm_path))

    return plot_files


def _extract_report_context(report: Any) -> EvaluationContext:
    """Resolve an EvaluationContext from an EvaluationReport or duck-typed report object."""
    raw_ctx = getattr(report, "context", None)
    if isinstance(raw_ctx, EvaluationContext):
        return raw_ctx
    if raw_ctx is not None:
        return EvaluationContext(
            algorithm=getattr(raw_ctx, "algorithm", "") or "",
            balanced=getattr(raw_ctx, "balanced", None),
            train_samples=getattr(raw_ctx, "train_samples", None),
            val_samples=getattr(raw_ctx, "val_samples", None),
        )
    return EvaluationContext(
        algorithm=getattr(report, "algorithm", "") or "",
        balanced=getattr(report, "balanced", None),
        train_samples=getattr(report, "train_samples", None),
        val_samples=getattr(report, "val_samples", None),
    )


def generate_evaluation_report(
    summary_data: dict[str, Any] | Any = None,
    opt_result: Any = None,
    report_file: Path | str | None = None,
    *,
    report: Any = None,
) -> None:
    """Generate executive markdown evaluation report with formatted comparison tables.

    Accepts either an EvaluationReport directly (via report or first argument),
    or summary_data dict + opt_result for backwards compatibility.
    """
    if report is None and hasattr(summary_data, "optimization") and hasattr(summary_data, "roc_auc"):
        report = summary_data
        if report_file is None and opt_result is not None:
            report_file = opt_result

    if report_file is None:
        raise ValueError("report_file must be specified")

    if report is not None:
        opt_result = report.optimization
        context = _extract_report_context(report)
        test_samples = len(report.y_true)
        roc_auc = report.roc_auc
        pr_auc = report.pr_auc
        brier_score = report.brier_score
    else:
        if summary_data is None:
            raise ValueError("summary_data or report must be provided")
        context = EvaluationContext(
            algorithm=summary_data.get("algorithm") or "",
            balanced=summary_data.get("balanced"),
            train_samples=summary_data.get("train_samples"),
            val_samples=summary_data.get("val_samples"),
        )
        test_samples = summary_data["test_samples"]
        roc_auc = summary_data.get("roc_auc")
        pr_auc = summary_data.get("pr_auc")
        brier_score = summary_data.get("brier_score")

    algorithm = context.algorithm or ""
    algorithm_display = f"`{algorithm}`" if algorithm else "Not specified"
    balanced = context.balanced
    if balanced is True:
        imbalance_strategy = "`balanced`"
    elif balanced is False:
        imbalance_strategy = "`unweighted`"
    else:
        imbalance_strategy = "Not specified"

    train_samples = context.train_samples
    val_samples = context.val_samples
    test_split_label = "20% stratified split"
    split_counts_line = ""
    if train_samples is not None and val_samples is not None:
        total_samples = train_samples + val_samples + test_samples
        if total_samples > 0:
            train_pct = (train_samples / total_samples) * 100
            test_pct = (test_samples / total_samples) * 100
            test_split_label = f"{test_pct:.0f}% stratified split"
            if val_samples > 0:
                val_pct = (val_samples / total_samples) * 100
                split_counts_line = (
                    f"\n- **Train / Validation Split Sizes**: {train_samples:,} train ({train_pct:.0f}%) / "
                    f"{val_samples:,} validation ({val_pct:.0f}%)"
                )
            else:
                split_counts_line = (
                    f"\n- **Train Split Size**: {train_samples:,} train ({train_pct:.0f}%)"
                )
        else:
            split_counts_line = f"\n- **Train Split Size**: {train_samples:,} train"
    elif train_samples is not None:
        split_counts_line = f"\n- **Train Split Size**: {train_samples:,} train"
    elif val_samples is not None and val_samples > 0:
        split_counts_line = f"\n- **Validation Split Size**: {val_samples:,} validation"

    def _fmt_score(val: float | None) -> str:
        return f"{val:.4f}" if val is not None else "N/A"

    def_m = opt_result.default_metrics
    f1_m = opt_result.f1_optimal_metrics
    cost_m = opt_result.cost_optimal_metrics

    savings_pct = (
        (opt_result.cost_savings / opt_result.cost_at_default) * 100
        if opt_result.cost_at_default > 0
        else 0.0
    )

    cost_matrix = getattr(report, "cost_matrix", None) or getattr(opt_result, "cost_matrix", None) or CostMatrix(cost_fn=200.0, cost_fp=20.0)

    out_file = Path(report_file)
    figures_dir = out_file.parent / "figures"
    shap_lines = [
        f"- **{label}**: `figures/{filename}`"
        for label, filename in _SHAP_FIGURES
        if (figures_dir / filename).exists()
    ]
    shap_section = (
        "\n".join(shap_lines)
        if shap_lines
        else "- *SHAP diagnostic figures are generated into `figures/` by `churn explain`.*"
    )

    content = f"""# Production Churn Model: Holdout Evaluation Report

## 1. Executive Summary
- **Evaluated Model Algorithm**: {algorithm_display}
- **Imbalance Strategy**: {imbalance_strategy}
- **Holdout Test Set Size**: {test_samples:,} customers ({test_split_label}){split_counts_line}
- **Holdout ROC-AUC**: `{_fmt_score(roc_auc)}`
- **Holdout PR-AUC**: `{_fmt_score(pr_auc)}`
- **Brier Calibration Score**: `{_fmt_score(brier_score)}` (lower is better, <0.15 indicates strong calibration)
- **Business Cost Savings at Optimal Cutoff**: **${opt_result.cost_savings:,.2f} ({savings_pct:.1f}% reduction in expected financial loss)**

---

## 2. Evaluation & Calibration Methodology
- **Data Partitioning (70/10/20 Stratified Split)**: Dataset is partitioned using a 70/10/20 stratified split into training (70%), validation (10%), and holdout test (20%) sets to preserve class balance across all evaluations.
- **Validation-Split Threshold Calibration**: Operating thresholds (max-F1 and cost-optimal cutoffs) are calibrated leak-free on the 10% validation split using a model trained exclusively on the 70% training split, never on post-refit in-sample predictions or the holdout test set.
- **Train+Val Refit & Final Scoring**: The final production model is refitted on the combined train+val data (80%) and evaluated once against the untouched 20% holdout test split using the validation-calibrated decision threshold.

---

## 3. Decision Threshold Comparison & Cost-Utility Threshold Optimization

Business Loss Formula: $\\text{{Loss}} = C_{{\\text{{FN}}}} \\times \\text{{FN}} + C_{{\\text{{FP}}}} \\times \\text{{FP}}$  
Assumed Matrix: $C_{{\\text{{FN}}}} = \\${cost_matrix.cost_fn:,.0f}$ (missed churner customer lifetime loss) vs. $C_{{\\text{{FP}}}} = \\${cost_matrix.cost_fp:,.0f}$ (cost of customer retention outreach).

| Decision Strategy | Threshold | Precision | Recall | F1 Score | F2 Score | False Negatives | False Positives | Expected Loss ($) |
|---|---|---|---|---|---|---|---|---|
| **Default Threshold** | `0.50` | `{def_m.precision:.3f}` | `{def_m.recall:.3f}` | `{def_m.f1:.3f}` | `{def_m.f2:.3f}` | `{def_m.fn:,}` | `{def_m.fp:,}` | **${def_m.cost:,.0f}** |
| **Max F1 Threshold** | `{f1_m.threshold:.2f}` | `{f1_m.precision:.3f}` | `{f1_m.recall:.3f}` | `{f1_m.f1:.3f}` | `{f1_m.f2:.3f}` | `{f1_m.fn:,}` | `{f1_m.fp:,}` | **${f1_m.cost:,.0f}** |
| **Cost-Optimal Threshold** | **`{cost_m.threshold:.2f}`** | `{cost_m.precision:.3f}` | **`{cost_m.recall:.3f}`** | `{cost_m.f1:.3f}` | **`{cost_m.f2:.3f}`** | **`{cost_m.fn:,}`** | `{cost_m.fp:,}` | **${cost_m.cost:,.0f}** |

---

## 4. Key Observations & Operational Recommendations
1. **Financial Leverage**: Shifting the decision cutoff from `0.50` down to **`{cost_m.threshold:.2f}`** captures **{def_m.fn - cost_m.fn} additional at-risk churners**, reducing missed churn loss from ${def_m.fn * cost_matrix.cost_fn:,.0f} to ${cost_m.fn * cost_matrix.cost_fn:,.0f}.
2. **Acceptable Outreach Volume**: While false alarms increase by {cost_m.fp - def_m.fp:,} customers, each outreach costs only ${cost_matrix.cost_fp:,.0f}, yielding a net business savings of **${opt_result.cost_savings:,.2f}**.
3. **Serving Recommendation**: Production scoring should apply the decision threshold `threshold={cost_m.threshold:.2f}` when routing customers to the retention team.

---

## 5. Diagnostic Visualizations
- **ROC Curve**: `figures/roc_curve.png`
- **Precision-Recall Curve**: `figures/pr_curve.png`
- **Calibration Diagram**: `figures/calibration_curve.png`
- **Cost Curve**: `figures/cost_curve.png`
- **Confusion Matrices**: `figures/confusion_matrix.png`
{shap_section}
"""
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(content)
