"""
dashboard/components/footer.py
================================
Consistent page footer across the Streamlit multi-page app.

Renders the project name, version, and quick status text via HTML.
"""

from __future__ import annotations

import streamlit as st

PROJECT_NAME: str = "Employee Attrition MLOps"
PROJECT_VERSION: str = "0.1.0"


def render_footer() -> None:
    """Render the standard app footer with project name and version."""
    st.markdown(
        f"""
        <div style="
            margin-top: 2.5rem;
            padding-top: 1rem;
            border-top: 1px solid #ddd;
            text-align: center;
            font-size: .8rem;
            color: #7F8C8D;
        ">
            🏢 <strong>{PROJECT_NAME}</strong> · v{PROJECT_VERSION}
            &nbsp;·&nbsp; FastAPI + Streamlit + MLflow
            &nbsp;·&nbsp; IBM HR Analytics dataset
        </div>
        """,
        unsafe_allow_html=True,
    )
