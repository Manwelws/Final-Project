"""Main Streamlit application entrypoint and 3-view top-navigation router for ChurnOps."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request

import streamlit as st

logger = logging.getLogger(__name__)

# Ensure repository src directory is prioritized in sys.path
SRC_DIR = str(Path(__file__).resolve().parent.parent.parent)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from final_project.dashboard.pages.kpi_overview import render_kpi_overview_page
from final_project.dashboard.pages.model_ops import render_model_ops_page
from final_project.dashboard.pages.retention_triage import render_retention_triage_page


def check_fastapi_health(url: str | None = None) -> bool:
    """Check if the local FastAPI inference service is running."""
    target_url = (
        url
        if url is not None
        else f"{os.getenv('CHURN_API_URL', 'http://127.0.0.1:8000').rstrip('/')}/health"
    )
    try:
        req = urllib.request.Request(target_url, method="GET")
        with urllib.request.urlopen(req, timeout=0.6) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError, OSError, ConnectionError) as exc:
        logger.debug("FastAPI health check probe failed for %s: %s", target_url, exc)
        return False


def main() -> None:
    """Run the ChurnOps Streamlit dashboard application with 3-view top navigation."""
    st.set_page_config(
        page_title="ChurnOps",
        page_icon=":material/analytics:",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    pages = [
        st.Page(
            render_kpi_overview_page,
            title="Executive overview",
            icon=":material/monitoring:",
            default=True,
        ),
        st.Page(
            render_retention_triage_page,
            title="Customer triage",
            icon=":material/person_search:",
        ),
        st.Page(
            render_model_ops_page,
            title="Model & drift ops",
            icon=":material/model_training:",
        ),
    ]

    pg = st.navigation(pages, position="top")

    try:
        pg.run()
    except (OSError, ValueError) as exc:
        logger.error("Error rendering dashboard page: %s", exc, exc_info=True)
        st.error(f"Unable to render this view: {exc}")


if __name__ == "__main__":
    main()
