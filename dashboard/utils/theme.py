"""
dashboard/utils/theme.py
========================
Shared color palette and CSS injection for the Employee Attrition dashboard.

Usage
-----
    from dashboard.utils.theme import PALETTE, RISK_COLORS, inject_css
    inject_css()   # call once per page, right after st.set_page_config
"""

from __future__ import annotations

import streamlit as st

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------

PALETTE: dict[str, str] = {
    "primary":   "#1F6FEB",   # blue  (steering spec)
    "primary_lt":"#D6EAFC",   # light blue tint
    "danger":    "#E74C3C",   # red   → High risk  (steering spec)
    "warning":   "#F39C12",   # amber → Medium risk (steering spec)
    "success":   "#2ECC71",   # green → Low risk   (steering spec)
    "neutral":   "#7F8C8D",   # grey
    "text":      "#1E1E2E",
    "bg":        "#FFFFFF",
    "bg_alt":    "#F0F2F6",
}

#: Map risk label → hex color
RISK_COLORS: dict[str, str] = {
    "Low":    PALETTE["success"],    # #2ECC71
    "Medium": PALETTE["warning"],    # #F39C12
    "High":   PALETTE["danger"],     # #E74C3C
}

# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------

_CSS = """
<style>
/* ── KPI cards ──────────────────────────────────────────────────────────── */
.kpi-card {
    background: white;
    border-radius: 12px;
    padding: 18px 22px;
    box-shadow: 0 2px 8px rgba(0,0,0,.08);
    text-align: center;
    min-height: 100px;
}
.kpi-card .kpi-value {
    font-size: 2rem;
    font-weight: 700;
    color: #1E1E2E;
    line-height: 1.1;
}
.kpi-card .kpi-label {
    font-size: .82rem;
    color: #7F8C8D;
    margin-top: 4px;
    text-transform: uppercase;
    letter-spacing: .05em;
}
.kpi-card .kpi-delta {
    font-size: .9rem;
    margin-top: 6px;
    font-weight: 600;
}
.kpi-card .kpi-delta.up   { color: #E8694C; }
.kpi-card .kpi-delta.down { color: #27AE60; }
.kpi-card .kpi-delta.neutral { color: #7F8C8D; }

/* ── Risk badges ────────────────────────────────────────────────────────── */
.badge {
    display: inline-block;
    padding: 3px 12px;
    border-radius: 20px;
    font-size: .8rem;
    font-weight: 700;
    color: white;
    text-transform: uppercase;
    letter-spacing: .06em;
}
.badge-Low    { background: #27AE60; }
.badge-Medium { background: #F5A623; }
.badge-High   { background: #E8694C; }

/* ── Sidebar polish ─────────────────────────────────────────────────────── */
[data-testid="stSidebar"] .block-container { padding-top: 1rem; }

/* ── Section headers ────────────────────────────────────────────────────── */
.section-header {
    font-size: 1.1rem;
    font-weight: 700;
    color: #4C9BE8;
    border-bottom: 2px solid #4C9BE8;
    padding-bottom: 4px;
    margin-bottom: 12px;
}

/* ── Progress bar in tables ─────────────────────────────────────────────── */
.prob-bar-wrap {
    background: #eee;
    border-radius: 4px;
    height: 10px;
    width: 100%;
    display: inline-block;
}
.prob-bar-fill {
    height: 10px;
    border-radius: 4px;
    display: block;
}

/* ── API status dot ─────────────────────────────────────────────────────── */
.status-dot {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    margin-right: 6px;
}
.status-dot.online  { background: #27AE60; }
.status-dot.offline { background: #E8694C; }
</style>
"""


def inject_css() -> None:
    """Inject shared custom CSS into the current Streamlit page.

    Call this once per page right after ``st.set_page_config`` (or at the
    top of the page script if page config is set in ``app.py``).
    """
    st.markdown(_CSS, unsafe_allow_html=True)


def risk_badge_html(risk: str) -> str:
    """Return an HTML risk-level badge string safe for ``st.markdown(..., unsafe_allow_html=True)``.

    Args:
        risk: One of ``"Low"``, ``"Medium"``, or ``"High"``.

    Returns:
        HTML ``<span>`` string.
    """
    css_class = f"badge badge-{risk}"
    return f'<span class="{css_class}">{risk}</span>'
