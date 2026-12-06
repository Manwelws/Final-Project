"""Light-mode dashboard theme tokens, Plotly styling, native layout helpers, and formatters."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import plotly.graph_objects as go
import streamlit as st

# Locked Light-Mode Color Palette Tokens (aligned with .streamlit/config.toml)
COLORS: dict[str, str] = {
    "bg": "#FFFFFF",
    "surface": "#F4F6F8",
    "surface_subtle": "#F8FAFC",
    "border": "#E5E7EB",
    "primary": "#0284C7",
    "success": "#059669",
    "warning": "#D97706",
    "danger": "#E11D48",
    "violet": "#7C3AED",
    "cyan": "#0891B2",
    "gray": "#6B7280",
    "text_main": "#111827",
    "text_muted": "#4B5563",
    "text_subtle": "#6B7280",
    # Temporary Wave 2 compatibility alias for untouched legacy pages (removed in D2-5)
    "secondary": "#7C3AED",
}

RISK_BADGE_COLORS: dict[str, str] = {
    "High": "red",
    "Medium": "orange",
    "Low": "green",
}

RISK_HEX_COLORS: dict[str, str] = {
    "High": "#E11D48",
    "Medium": "#D97706",
    "Low": "#059669",
}

STATUS_BADGE_COLORS: dict[str, str] = {
    "API Connected": "green",
    "Standalone": "gray",
    "PSI Alert": "orange",
    "Retrained": "blue",
    "Stable": "green",
}

CHART_HEIGHT_COMPACT: int = 340
CHART_HEIGHT_WIDE: int = 380


def get_plotly_layout_defaults(height: int | None = None) -> dict[str, Any]:
    """Return unified light-mode layout defaults for Plotly figures."""
    layout: dict[str, Any] = {
        "template": "plotly_white",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {
            "family": "Plus Jakarta Sans, -apple-system, BlinkMacSystemFont, sans-serif",
            "color": COLORS["text_main"],
            "size": 12,
        },
        "margin": {"l": 40, "r": 24, "t": 56, "b": 40},
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.08,
            "xanchor": "left",
            "x": 0.0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"color": COLORS["text_muted"], "size": 12},
        },
        "hoverlabel": {
            "bgcolor": COLORS["bg"],
            "bordercolor": COLORS["border"],
            "font": {"color": COLORS["text_main"], "size": 12},
        },
    }
    if height is not None:
        layout["height"] = height
    return layout


def style_plotly_figure(fig: go.Figure, *, height: int | None = None) -> go.Figure:
    """Apply consistent light-mode styling to a Plotly figure while preserving titles and ranges."""
    fig.update_layout(**get_plotly_layout_defaults(height=height))
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        showline=True,
        linecolor=COLORS["border"],
        tickfont={"color": COLORS["text_muted"]},
        title_font={"color": COLORS["text_muted"]},
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=COLORS["border"],
        zeroline=False,
        showline=False,
        tickfont={"color": COLORS["text_muted"]},
        title_font={"color": COLORS["text_muted"]},
    )
    return fig


def render_page_header(
    title: str,
    subtitle: str,
    *,
    right_slot: Callable[[], None] | None = None,
) -> None:
    """Render a native Streamlit page header with optional right-aligned status slot."""
    with st.container(
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
    ):
        with st.container():
            st.title(title)
            st.caption(subtitle)
        if right_slot is not None:
            with st.container(width="content"):
                right_slot()


def render_missing_model_error(detail: str | None = None) -> None:
    """Render a crisp missing-model error banner with recovery command and halt page execution."""
    message = (
        "Production model artifact is unavailable. "
        "Train the model first by running `uv run churn train` from the project root."
    )
    if detail:
        message = f"{message}\n\nDetails: `{detail}`"
    st.error(message)
    st.stop()


def format_currency_whole(value: float) -> str:
    """Format portfolio currency amounts as whole dollars (e.g., '$12,340', '-$1,235')."""
    rounded = round(float(value))
    if rounded < 0:
        return f"-${abs(rounded):,}"
    return f"${rounded:,}"


def format_monthly_charge(value: float) -> str:
    """Format per-customer monthly charges with 2 decimal places (e.g., '$90.35/mo')."""
    amount = float(value)
    if amount < 0:
        return f"-${abs(amount):,.2f}/mo"
    return f"${amount:,.2f}/mo"


def format_prob(value: float) -> str:
    """Format churn probabilities as percentages with 1 decimal place (e.g., '71.0%')."""
    return f"{float(value) * 100.0:.1f}%"


def format_pp_delta(delta_pp: float) -> str:
    """Format percentage-point deltas with 1 decimal place (e.g., '-62.0 pp', '+5.2 pp', '0.0 pp')."""
    val = float(delta_pp)
    if abs(val) < 0.05:
        return "0.0 pp"
    return f"{val:+.1f} pp"


def format_auc(value: float) -> str:
    """Format ROC-AUC / PR-AUC metrics with 3 decimal places (e.g., '0.842')."""
    return f"{float(value):.3f}"


def format_psi(value: float) -> str:
    """Format Population Stability Index (PSI) values with 2 decimal places (e.g., '0.31')."""
    return f"{float(value):.2f}"


def format_count(value: int | float) -> str:
    """Format integer counts with thousands separators (e.g., '1,409')."""
    return f"{int(round(float(value))):,}"


# ---------------------------------------------------------------------------
# Temporary native compatibility shims for untouched Wave 2 pages (removed in D2-5)
# ---------------------------------------------------------------------------


def apply_custom_styles() -> None:
    """No-op compatibility shim; theme styling is now driven by .streamlit/config.toml."""
    return None


def render_hero(title: str, subtitle: str, badge: str | None = None) -> None:
    """Lightweight native compatibility shim for legacy page headers."""
    if badge:
        st.badge(badge, color="blue")
    st.subheader(title)
    st.caption(subtitle)


def render_metric_card(
    label: str,
    value: str,
    delta: str | None = None,
    delta_variant: str = "positive",
    subtext: str | None = None,
    icon: str | None = None,
    *,
    delta_type: str | None = None,
    sublabel: str | None = None,
) -> None:
    """Lightweight native compatibility shim using st.metric inside a bordered container."""
    del delta_variant, delta_type, icon  # unused in native shim
    effective_subtext = sublabel if sublabel is not None else subtext
    with st.container(border=True):
        st.metric(label=label, value=value, delta=delta, border=False)
        if effective_subtext:
            st.caption(effective_subtext)
