"""Operational churn risk tiers and retention playbooks."""

from __future__ import annotations

from dataclasses import dataclass

HIGH_RISK_THRESHOLD = 0.50


@dataclass(frozen=True)
class RiskTierPlaybook:
    """Operational display tokens and retention playbook for a churn risk tier."""

    tier: str
    label: str
    badge_color: str
    hex_color: str
    action_title: str
    action_summary: str


RISK_TIER_PLAYBOOKS: dict[str, RiskTierPlaybook] = {
    "Low": RiskTierPlaybook(
        tier="Low",
        label="Low risk",
        badge_color="green",
        hex_color="#059669",
        action_title="Monitor / Loyalty Track",
        action_summary="No paid intervention required; continue standard loyalty engagement.",
    ),
    "Medium": RiskTierPlaybook(
        tier="Medium",
        label="Medium risk",
        badge_color="orange",
        hex_color="#D97706",
        action_title="Elevated Risk — Automated Outreach",
        action_summary=(
            "Trigger low-touch automated retention campaign "
            "($20 soft offer / self-serve upgrade nudge)."
        ),
    ),
    "High": RiskTierPlaybook(
        tier="High",
        label="High risk",
        badge_color="red",
        hex_color="#E11D48",
        action_title="High-Touch Specialist Save",
        action_summary=(
            "Escalate to retention specialist call with targeted "
            "contract or service-bundle save offer."
        ),
    ),
}


def get_risk_playbook(tier: str) -> RiskTierPlaybook:
    """Return the operational playbook for a known risk tier."""
    try:
        return RISK_TIER_PLAYBOOKS[tier]
    except KeyError as exc:
        raise ValueError(f"Unknown risk tier: {tier!r}") from exc


def classify_risk(probability: float, decision_threshold: float) -> str:
    """Assign an operational tier from the churn probability and decision threshold."""
    if probability >= HIGH_RISK_THRESHOLD:
        return "High"
    if probability >= decision_threshold:
        return "Medium"
    return "Low"
