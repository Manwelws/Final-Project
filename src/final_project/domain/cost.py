"""Domain value objects for business cost and threshold calculation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class CostMatrix:
    """Financial cost matrix for customer churn classification.

    Attributes:
        cost_fn: Business loss of a missed churner (False Negative), e.g. $200 customer lifetime value.
        cost_fp: Cost of retention outreach to a retained customer (False Positive), e.g. $20 incentive.
        cost_tp: Net cost of correctly contacting a churner who is retained (defaults to 0).
        cost_tn: Cost of correctly leaving a retained customer alone (defaults to 0).
        retention_offer_cost: Gross cost of one outreach offer; falls back to ``cost_fp`` when unset.
        saved_customer_value: Value credited for a retained churner; falls back to ``cost_fn`` when unset.

    The original two fields and ``compute_loss`` semantics are unchanged. The extra
    fields are opt-in so existing callers (evaluation, dashboard, reporting) keep
    identical behaviour. The empirical threshold search is intentionally not
    duplicated here; ``cost_optimal_threshold`` delegates to Person 2's
    ``final_project.evaluation.optimize_threshold``.
    """

    cost_fn: float = 200.0
    cost_fp: float = 20.0
    cost_tp: float = 0.0
    cost_tn: float = 0.0
    retention_offer_cost: float | None = None
    saved_customer_value: float | None = None

    @property
    def offer_cost(self) -> float:
        """Gross cost of a single retention offer."""
        return self.cost_fp if self.retention_offer_cost is None else float(self.retention_offer_cost)

    @property
    def saved_value(self) -> float:
        """Value credited when a would-be churner is retained."""
        return self.cost_fn if self.saved_customer_value is None else float(self.saved_customer_value)

    def validate_costs(self) -> None:
        """Validate that all configured monetary values are finite and non-negative."""
        values: dict[str, float | None] = {
            "cost_fn": self.cost_fn,
            "cost_fp": self.cost_fp,
            "cost_tp": self.cost_tp,
            "cost_tn": self.cost_tn,
            "retention_offer_cost": self.retention_offer_cost,
            "saved_customer_value": self.saved_customer_value,
        }
        for name, value in values.items():
            if value is None:
                continue
            number = float(value)
            if not math.isfinite(number) or number < 0.0:
                raise ValueError(f"{name} must be finite and non-negative, got {value!r}")

    @staticmethod
    def _validate_probability(probability: float) -> float:
        """Coerce and validate a churn probability in the inclusive [0, 1] range."""
        value = float(probability)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"probability must be finite and in [0, 1], got {probability!r}")
        return value

    def compute_loss(self, fn: int, fp: int) -> float:
        """Calculate total business loss given false negatives and false positives."""
        return float(self.cost_fn * fn + self.cost_fp * fp)

    def total_cost(self, fn: int, fp: int) -> float:
        """Alias for compute_loss."""
        return self.compute_loss(fn, fp)

    def compute_net_savings(self, default_loss: float, optimal_loss: float) -> float:
        """Calculate dollar savings achieved by cost-optimal threshold over default 0.50 cutoff."""
        return float(default_loss - optimal_loss)

    def compute_loss_reduction_pct(self, default_loss: float, optimal_loss: float) -> float:
        """Calculate percentage loss reduction relative to baseline default cutoff."""
        if default_loss <= 0.0:
            return 0.0
        return float((default_loss - optimal_loss) / default_loss * 100.0)

    def compute_campaign_roi(self, gross_revenue_saved: float, campaign_cost: float) -> float:
        """Calculate campaign return-on-investment multiple."""
        if campaign_cost <= 0.0:
            return 0.0
        return float(gross_revenue_saved / campaign_cost)

    def expected_cost(
        self,
        probability: float,
        *,
        threshold: float | None = None,
        intervene: bool | None = None,
    ) -> float:
        """Return incremental net cost for one customer under a retention decision.

        With outreach the cost is ``offer_cost - probability * saved_value`` and can
        be negative (a net gain). Without outreach the incremental cost is zero;
        ``expected_loss`` covers the opportunity-cost view. If neither ``threshold``
        nor ``intervene`` is supplied, outreach is assumed.
        """
        prob = self._validate_probability(probability)
        if intervene is None:
            intervene = True if threshold is None else prob >= self._validate_probability(threshold)
        if not intervene:
            return 0.0
        return float(self.offer_cost - prob * self.saved_value)

    def expected_benefit(self, probability: float) -> float:
        """Return expected net benefit of contacting one customer rather than ignoring them."""
        prob = self._validate_probability(probability)
        return float(prob * self.saved_value - self.offer_cost)

    def expected_loss(self, probability: float, *, intervene: bool = False) -> float:
        """Return confusion-matrix expected loss using FN/FP/TP/TN costs.

        This is the per-customer analogue of ``compute_loss`` and uses the extra
        ``cost_tp`` and ``cost_tn`` fields; defaults preserve the legacy two-cost view.
        """
        prob = self._validate_probability(probability)
        if intervene:
            return float((1.0 - prob) * self.cost_fp + prob * self.cost_tp)
        return float(prob * self.cost_fn + (1.0 - prob) * self.cost_tn)

    def cost_optimal_threshold(
        self,
        y_true: np.ndarray | Sequence[int],
        y_probs: np.ndarray | Sequence[float],
        *,
        step: float = 0.01,
    ) -> float:
        """Return the empirical cost-optimal cutoff, reusing Person 2's threshold optimizer.

        A lazy import avoids the existing ``evaluation -> domain.cost`` import cycle.
        This method intentionally performs no additional threshold sweep.
        """
        y_true_arr = np.asarray(y_true)
        y_probs_arr = np.asarray(y_probs, dtype=float)
        from final_project.evaluation import optimize_threshold

        result = optimize_threshold(
            y_true=y_true_arr,
            y_probs=y_probs_arr,
            cost_matrix=self,
            step=step,
        )
        return float(result.cost_optimal_threshold)
