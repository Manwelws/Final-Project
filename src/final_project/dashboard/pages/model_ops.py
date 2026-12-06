"""Consolidated Model & Drift Ops Hub (Drift & Retraining, Model Benchmark, MLflow Experiments)."""

from __future__ import annotations

import streamlit as st

from final_project.dashboard.copilot_drawer import render_copilot_header_controls
from final_project.dashboard.pages.drift_monitor import render_drift_section
from final_project.dashboard.pages.experiment_hub import render_mlflow_experiments_section
from final_project.dashboard.pages.model_diagnostics import render_model_benchmark_section
from final_project.dashboard.styles import render_page_header

_SECTION_OPTIONS: list[str] = [
    "Drift & retraining",
    "Model benchmark",
    "MLflow experiments",
]


def render_model_ops_page() -> None:
    """Render the consolidated Model & drift ops page with segmented control navigation."""
    render_page_header(
        "Model & drift ops",
        "Dual Monitoring & Retraining Architecture, production champion diagnostics, and MLflow experiment tracking.",
        right_slot=lambda: render_copilot_header_controls("Model & drift ops"),
    )

    section = st.segmented_control(
        "Operations view",
        _SECTION_OPTIONS,
        default="Drift & retraining",
        label_visibility="collapsed",
        key="model_ops_section",
    )

    if section == "Model benchmark":
        render_model_benchmark_section()
    elif section == "MLflow experiments":
        render_mlflow_experiments_section()
    else:
        render_drift_section()


if __name__ == "__main__":
    render_model_ops_page()
