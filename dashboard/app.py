"""
dashboard/app.py
================
Entry point for the Employee Attrition MLOps Streamlit multi-page application.

This file sets the global page configuration, injects shared CSS, and renders
the sidebar navigation with an API status indicator.  Actual page content
lives in ``dashboard/pages/``.

Pages
-----
- 1_HR_Dashboard.py      — Workforce KPIs, attrition charts, high-risk table
- 2_Prediction_System.py — Single-employee form → risk gauge + factors
- 3_MLOps_Dashboard.py   — Model metadata, Prometheus metrics

Usage
-----
    streamlit run dashboard/app.py

    # Custom API URL (spec requirement: reads from API_URL env var)
    API_URL=http://api:8000 streamlit run dashboard/app.py
"""

from __future__ import annotations

import logging

import streamlit as st

from dashboard.components.api_client import API_BASE_URL, get_health
from dashboard.components.cards import api_status_indicator
from dashboard.utils.theme import inject_css

logging.basicConfig(
    level="INFO",
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global page config — MUST be the very first Streamlit call in the app
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Employee Attrition MLOps",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": "https://github.com/your-org/employee-attrition-mlops",
        "Report a bug": "https://github.com/your-org/employee-attrition-mlops/issues",
        "About": "Employee Attrition MLOps Dashboard — v0.1.0",
    },
)

# Inject shared custom CSS (KPI cards, badges, status dot, etc.)
inject_css()

# ---------------------------------------------------------------------------
# Sidebar — logo, title, navigation, API status
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        "<div style='text-align:center;padding:8px 0 4px'>"
        "<span style='font-size:2.4rem'>🏢</span><br>"
        "<span style='font-size:1.1rem;font-weight:700;color:#4C9BE8'>"
        "Attrition MLOps</span>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.caption(f"API: `{API_BASE_URL}`")
    st.markdown("---")

    # ── API status indicator ──────────────────────────────────────────────────
    health = get_health()
    is_online = health is not None and health.get("status") == "ok"
    api_status_indicator(is_online)

    if is_online:
        model_ready = health.get("model_ready", False)
        version     = health.get("version", "?")
        st.caption(
            f"Model ready: {'✅' if model_ready else '⚠️ No'}  ·  v{version}"
        )
    else:
        st.caption("Start the FastAPI server to enable predictions.")

    st.markdown("---")
    st.caption(
        "Navigate using the **pages** in the sidebar above ↑  \n"
        "or select a page from the top-left menu."
    )

# ---------------------------------------------------------------------------
# Landing page — shown when no page is selected
# ---------------------------------------------------------------------------
st.title("🏢 Employee Attrition MLOps Dashboard")
st.markdown(
    """
    Welcome to the **Employee Attrition MLOps** interactive dashboard.

    Use the sidebar to navigate between pages:

    | Page | Description |
    |---|---|
    | 📊 **HR Dashboard** | Workforce KPIs, attrition analysis charts, high-risk employee table |
    | 🔮 **Prediction System** | Enter employee details and get a live attrition risk score |
    | ⚙️ **MLOps Dashboard** | Model metadata, live Prometheus metrics, drift report |

    ---
    **Data source:** IBM HR Analytics Employee Attrition dataset (1,470 employees)  
    **Model:** Best-performing classifier from the MLflow experiment registry  
    **API:** FastAPI service at `{api_url}`
    """.format(api_url=API_BASE_URL)
)

col1, col2, col3 = st.columns(3)
with col1:
    st.info("📊 **HR Dashboard**\n\nExplore workforce data with interactive filters and charts.")
with col2:
    st.success("🔮 **Prediction System**\n\nGet a real-time risk score for any employee profile.")
with col3:
    if is_online:
        st.success("⚙️ **MLOps Dashboard**\n\nAPI is online and ready.")
    else:
        st.error("⚙️ **MLOps Dashboard**\n\nAPI offline — start the FastAPI server.")
