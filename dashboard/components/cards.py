"""
dashboard/components/cards.py
==============================
Reusable KPI metric card components for the Employee Attrition dashboard.

Each function renders HTML via ``st.markdown(..., unsafe_allow_html=True)``.
Inject ``dashboard.utils.theme.inject_css()`` once per page before calling
any card function.

Usage
-----
    from dashboard.components.cards import kpi_card, kpi_row
    with col:
        kpi_card("Total Employees", "1,470")
"""

from __future__ import annotations

import streamlit as st
from dashboard.utils.theme import PALETTE


def kpi_card(
    label: str,
    value: str,
    delta: str = "",
    delta_direction: str = "neutral",
    icon: str = "",
) -> None:
    """Render a single KPI card using custom HTML/CSS.

    Args:
        label:           Card label (e.g. ``"Total Employees"``).
        value:           Primary metric value (e.g. ``"1,470"``).
        delta:           Optional sub-text (e.g. ``"+12% vs last year"``).
        delta_direction: One of ``"up"``, ``"down"``, ``"neutral"``
                         (controls color: up=red for attrition context,
                          down=green, neutral=grey).
        icon:            Optional emoji or icon string prepended to the label.
    """
    icon_html = f"{icon} " if icon else ""
    delta_html = (
        f'<div class="kpi-delta {delta_direction}">{delta}</div>'
        if delta
        else ""
    )
    card_html = f"""
<div class="kpi-card">
  <div class="kpi-value">{value}</div>
  <div class="kpi-label">{icon_html}{label}</div>
  {delta_html}
</div>
"""
    st.markdown(card_html, unsafe_allow_html=True)


def kpi_row(
    metrics: list[dict],
) -> None:
    """Render a horizontal row of KPI cards using Streamlit columns.

    Args:
        metrics: List of dicts, each with keys accepted by :func:`kpi_card`:
                 ``label``, ``value``, and optionally ``delta``,
                 ``delta_direction``, ``icon``.

    Example::

        kpi_row([
            {"label": "Total Employees", "value": "1,470", "icon": "👥"},
            {"label": "Attrition Rate",  "value": "16.1%", "delta": "▲ at risk",
             "delta_direction": "up"},
        ])
    """
    cols = st.columns(len(metrics))
    for col, metric in zip(cols, metrics):
        with col:
            kpi_card(**metric)
    # Small vertical spacer
    st.markdown("<br>", unsafe_allow_html=True)


def api_status_indicator(is_online: bool) -> None:
    """Render a colored status indicator for the API health.

    Args:
        is_online: ``True`` if the API /health check succeeded.
    """
    dot_class = "online" if is_online else "offline"
    label     = "API Online" if is_online else "API Offline"
    color     = PALETTE["success"] if is_online else PALETTE["danger"]
    html = (
        f'<div style="display:flex;align-items:center;gap:6px;">'
        f'<span class="status-dot {dot_class}"></span>'
        f'<span style="color:{color};font-weight:600;font-size:.9rem;">{label}</span>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)
