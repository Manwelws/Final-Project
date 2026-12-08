"""Retention decision policies built on the agreed churn prediction contract."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Any, Literal

from final_project.domain.cost import CostMatrix
from final_project.domain.risk import classify_risk

RetentionAction = Literal["offer_retention", "monitor"]
CustomerScore = tuple[str, float] | Mapping[str, Any]


@dataclass(frozen=True)
class RetentionConfig:
    """Configuration shared by all retention policies.

    Attributes:
        decision_threshold: Cost-optimal cutoff applied to churn probabilities.
        cost_matrix: Economics used for expected cost and benefit calculations.
        budget: Maximum number of outreach offers per scored batch; required by the
            budget-constrained policy.
    """

    decision_threshold: float = 0.10
    cost_matrix: CostMatrix = field(default_factory=CostMatrix)
    budget: int | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.decision_threshold) or not 0.0 <= self.decision_threshold <= 1.0:
            raise ValueError(
                f"decision_threshold must be finite and in [0, 1], got {self.decision_threshold!r}"
            )
        self.cost_matrix.validate_costs()
        if self.budget is not None and self.budget < 0:
            raise ValueError(f"budget must be non-negative, got {self.budget!r}")


@dataclass(frozen=True)
class RetentionDecision:
    """Structured output of a retention policy for one customer."""

    customer_id: str
    probability: float
    risk_category: str
    action: RetentionAction
    expected_cost: float
    expected_benefit: float
    reason: str


class RetentionPolicy:
    """Apply threshold, cost-optimal, and budget-constrained retention rules."""

    def __init__(self, config: RetentionConfig | None = None):
        """Initialize the policy with a shared configuration."""
        self.config = config or RetentionConfig()

    def threshold_decision(self, customer_id: str, probability: float) -> RetentionDecision:
        """Decide outreach from the configured probability cutoff."""
        prob = self._validate_probability(probability)
        offer = prob >= self.config.decision_threshold
        action: RetentionAction = "offer_retention" if offer else "monitor"
        reason = (
            f"probability {prob:.4f} {'>=' if offer else '<'} "
            f"decision threshold {self.config.decision_threshold:.4f}"
        )
        return self._build_decision(customer_id, prob, action, reason)

    def cost_optimal_decision(self, customer_id: str, probability: float) -> RetentionDecision:
        """Decide outreach from the per-customer expected benefit.

        A zero benefit is treated as outreach because it matches the inclusive
        probability cutoff when saved value equals the missed-churn cost.
        """
        prob = self._validate_probability(probability)
        benefit = self.config.cost_matrix.expected_benefit(prob)
        offer = benefit >= 0.0
        action: RetentionAction = "offer_retention" if offer else "monitor"
        reason = (
            f"expected benefit ${benefit:,.2f} {'>=' if offer else '<'} 0 "
            f"(offer ${self.config.cost_matrix.offer_cost:,.2f}, "
            f"saved value ${self.config.cost_matrix.saved_value:,.2f})"
        )
        return self._build_decision(customer_id, prob, action, reason)

    def budget_constrained_decisions(
        self,
        customers: Sequence[CustomerScore],
    ) -> list[RetentionDecision]:
        """Allocate at most ``config.budget`` offers to the highest-benefit customers.

        Only customers who clear the probability cutoff and have positive expected
        benefit are eligible. Ties are broken by higher probability, then customer id.
        Output preserves input order.
        """
        budget = self.config.budget
        if budget is None:
            raise ValueError("budget must be configured for budget-constrained decisions")

        scores = [self._normalize_customer(customer) for customer in customers]
        eligible: list[tuple[str, float, float]] = []
        for customer_id, probability in scores:
            benefit = self.config.cost_matrix.expected_benefit(probability)
            if benefit > 0.0 and probability >= self.config.decision_threshold:
                eligible.append((customer_id, probability, benefit))

        ranked = sorted(eligible, key=lambda row: (-row[2], -row[1], row[0]))
        selected = {row[0] for row in ranked[:budget]}
        rank_by_id = {row[0]: index + 1 for index, row in enumerate(ranked[:budget])}

        decisions: list[RetentionDecision] = []
        for customer_id, probability in scores:
            if customer_id in selected:
                action: RetentionAction = "offer_retention"
                reason = (
                    f"rank {rank_by_id[customer_id]} of {len(ranked)} by expected benefit "
                    f"(budget {budget})"
                )
            else:
                action = "monitor"
                reason = f"outside budget of {budget} or below decision threshold"
            decisions.append(self._build_decision(customer_id, probability, action, reason))
        return decisions

    @staticmethod
    def _validate_probability(probability: float) -> float:
        """Coerce and validate a churn probability in the inclusive [0, 1] range."""
        value = float(probability)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"probability must be finite and in [0, 1], got {probability!r}")
        return value

    @staticmethod
    def _normalize_customer(customer: CustomerScore) -> tuple[str, float]:
        """Normalize a customer score given as a tuple or mapping."""
        if isinstance(customer, Mapping):
            customer_id = customer.get("customer_id", customer.get("CustomerID"))
            probability = customer.get("probability", customer.get("churn_probability"))
            if customer_id is None or probability is None:
                raise ValueError(
                    "customer mapping must contain 'customer_id' (or 'CustomerID') "
                    "and 'probability' (or 'churn_probability')"
                )
            return str(customer_id), RetentionPolicy._validate_probability(probability)
        if isinstance(customer, (tuple, list)) and len(customer) == 2:
            return str(customer[0]), RetentionPolicy._validate_probability(customer[1])
        raise TypeError(f"Unsupported customer score type: {type(customer).__name__}")

    def _build_decision(
        self,
        customer_id: str,
        probability: float,
        action: RetentionAction,
        reason: str,
    ) -> RetentionDecision:
        """Assemble a decision using the shared cost matrix and risk tier classifier."""
        risk_category = classify_risk(
            probability,
            self.config.decision_threshold,
            clamp_high_to_decision_threshold=True,
        )
        if action == "offer_retention":
            expected_cost = self.config.cost_matrix.expected_cost(probability, intervene=True)
            expected_benefit = self.config.cost_matrix.expected_benefit(probability)
        else:
            expected_cost = 0.0
            expected_benefit = 0.0
        return RetentionDecision(
            customer_id=customer_id,
            probability=probability,
            risk_category=risk_category,
            action=action,
            expected_cost=expected_cost,
            expected_benefit=expected_benefit,
            reason=reason,
        )
