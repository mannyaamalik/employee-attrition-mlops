"""
dashboard/pages/1_HR_Dashboard.py
===================================
HR Analytics Dashboard page.

Layout (top → bottom)
---------------------
1. Row of 4 KPI cards: Total Employees, Attrition Rate, Employees Who Left,
   Average Monthly Income.
2. Sidebar filters: Department, JobRole, Gender, Age range, OverTime.
   All charts and KPIs update live based on filters.
3. Six charts in a 2-column grid (all Plotly, interactive):
   - Attrition by Department (grouped bar)
   - Attrition by Job Role (horizontal bar, sorted by rate)
   - Attrition by Age Group (combo bar + line)
   - Attrition by OverTime (donut)
   - Monthly Income vs Attrition (box plot)
   - Job Satisfaction vs Attrition rate (bar)
4. High-Risk Employees table: top 20 by leave probability (scored via API
   or local model fallback), with color-coded risk badge and CSV download.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Allow importing from sibling packages when run directly by Streamlit
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dashboard.components.api_client import post_predict_batch
from dashboard.components.cards import kpi_row
from dashboard.components.charts import (
    attrition_by_age_group,
    attrition_by_dept,
    attrition_by_overtime,
    attrition_rate_by_role,
    income_vs_attrition_box,
    job_satisfaction_vs_attrition,
)
from dashboard.utils.data_loader import (
    DEPARTMENTS,
    JOB_ROLES,
    apply_sidebar_filters,
    load_raw_data,
)
from dashboard.utils.theme import RISK_COLORS, inject_css, risk_badge_html
from dashboard.components.footer import render_footer

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Page config & CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="HR Dashboard | Attrition MLOps",
    page_icon="📊",
    layout="wide",
)
inject_css()

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
try:
    df_full = load_raw_data()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar filters
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🔽 Filters")

    sel_dept = st.multiselect(
        "Department",
        options=DEPARTMENTS,
        default=DEPARTMENTS,
        help="Filter by department",
    )

    sel_role = st.multiselect(
        "Job Role",
        options=JOB_ROLES,
        default=JOB_ROLES,
        help="Filter by job role",
    )

    sel_gender = st.multiselect(
        "Gender",
        options=["Female", "Male"],
        default=["Female", "Male"],
    )

    age_min, age_max = int(df_full["Age"].min()), int(df_full["Age"].max())
    sel_age = st.slider(
        "Age Range",
        min_value=age_min,
        max_value=age_max,
        value=(age_min, age_max),
        step=1,
    )

    sel_overtime = st.multiselect(
        "OverTime",
        options=["No", "Yes"],
        default=["No", "Yes"],
    )

    st.markdown("---")
    if st.button("↺ Reset Filters", use_container_width=True):
        st.rerun()

# Apply filters
df = apply_sidebar_filters(
    df_full,
    departments=sel_dept or None,
    job_roles=sel_role or None,
    genders=sel_gender or None,
    age_range=sel_age,
    overtime=sel_overtime or None,
)

if df.empty:
    st.warning("No employees match the current filters. Try widening your selection.")
    st.stop()

# ---------------------------------------------------------------------------
# KPI row
# ---------------------------------------------------------------------------
st.title("📊 HR Analytics Dashboard")
st.caption(
    f"IBM HR Analytics dataset · {len(df):,} employees (filtered from {len(df_full):,})"
)

total       = len(df)
left        = int(df["Attrition_bin"].sum())
rate        = left / total if total else 0.0
avg_income  = df["MonthlyIncome"].mean()

kpi_row([
    {
        "label": "Total Employees",
        "value": f"{total:,}",
        "icon":  "👥",
    },
    {
        "label":           "Attrition Rate",
        "value":           f"{rate:.1%}",
        "delta":           f"{'▲' if rate > 0.161 else '▼'} vs 16.1% baseline",
        "delta_direction": "up" if rate > 0.161 else "down",
        "icon":            "📉",
    },
    {
        "label": "Employees Who Left",
        "value": f"{left:,}",
        "icon":  "🚪",
    },
    {
        "label": "Avg Monthly Income",
        "value": f"${avg_income:,.0f}",
        "icon":  "💰",
    },
])

st.markdown("---")

# ---------------------------------------------------------------------------
# Chart grid  (2 columns × 3 rows)
# ---------------------------------------------------------------------------

# Row 1
col_a, col_b = st.columns(2)
with col_a:
    st.markdown('<div class="section-header">Attrition by Department</div>',
                unsafe_allow_html=True)
    st.plotly_chart(attrition_by_dept(df), use_container_width=True)

with col_b:
    st.markdown('<div class="section-header">Attrition Rate by Job Role</div>',
                unsafe_allow_html=True)
    st.plotly_chart(attrition_rate_by_role(df), use_container_width=True)

# Row 2
col_c, col_d = st.columns(2)
with col_c:
    st.markdown('<div class="section-header">Attrition by Age Group</div>',
                unsafe_allow_html=True)
    st.plotly_chart(attrition_by_age_group(df), use_container_width=True)

with col_d:
    st.markdown('<div class="section-header">Attrition by OverTime</div>',
                unsafe_allow_html=True)
    st.plotly_chart(attrition_by_overtime(df), use_container_width=True)

# Row 3
col_e, col_f = st.columns(2)
with col_e:
    st.markdown('<div class="section-header">Monthly Income vs Attrition</div>',
                unsafe_allow_html=True)
    st.plotly_chart(income_vs_attrition_box(df), use_container_width=True)

with col_f:
    st.markdown('<div class="section-header">Job Satisfaction vs Attrition Rate</div>',
                unsafe_allow_html=True)
    st.plotly_chart(job_satisfaction_vs_attrition(df), use_container_width=True)

st.markdown("---")

# ---------------------------------------------------------------------------
# High-Risk Employees table
# ---------------------------------------------------------------------------
st.markdown("### 🚨 High-Risk Employees — Top 20 by Leave Probability")

_SCORE_COLS = [
    "Age", "MonthlyIncome", "OverTime", "JobSatisfaction", "YearsAtCompany",
    "JobRole", "WorkLifeBalance", "JobLevel", "NumCompaniesWorked",
    "DistanceFromHome", "Gender", "Department",
]


@st.cache_data(ttl=120, show_spinner=False)
def _score_employees(records_tuple: tuple) -> list[dict]:
    """Score employees via the batch prediction API.

    Args:
        records_tuple: Tuple of dicts (hashable for cache key).

    Returns:
        List of prediction result dicts.
    """
    records = list(records_tuple)
    results, err = post_predict_batch(records)
    if results:
        return results
    # Fallback: use local model if API unavailable
    logger.warning("Batch API unavailable (%s) — falling back to local model", err)
    try:
        from src.predict import load_model, predict_batch
        model = load_model()
        preds = predict_batch(records, model=model)
        return [p.to_dict() for p in preds]
    except Exception as local_exc:
        logger.error("Local model fallback also failed: %s", local_exc)
        return []


with st.spinner("Scoring employees…"):
    # Score the filtered employees (up to 500 to stay within API limits)
    score_df = df[_SCORE_COLS].head(500)
    records  = score_df.to_dict(orient="records")
    scores   = _score_employees(tuple(map(lambda d: tuple(sorted(d.items())), records)))

if not scores:
    st.warning(
        "Could not score employees. Start the API server or ensure the local model "
        "file `models/best_model.pkl` exists."
    )
else:
    # Build result table
    result_rows = []
    for i, (_, orig_row) in enumerate(score_df.iterrows()):
        if i >= len(scores):
            break
        s = scores[i]
        result_rows.append({
            "JobRole":        orig_row["JobRole"],
            "Department":     orig_row["Department"],
            "Age":            int(orig_row["Age"]),
            "MonthlyIncome":  int(orig_row["MonthlyIncome"]),
            "OverTime":       orig_row["OverTime"],
            "Risk Level":     s.get("risk_level", "?"),
            "Leave Prob":     float(s.get("leave_probability", 0.0)),
        })

    # Sort by leave probability descending, take top 20
    result_df = (
        pd.DataFrame(result_rows)
        .sort_values("Leave Prob", ascending=False)
        .head(20)
        .reset_index(drop=True)
    )
    result_df.index += 1

    # ── Render with color-coded Risk Level and progress bar ──────────────────
    def _render_risk(val: str) -> str:
        c = RISK_COLORS.get(val, "#7F8C8D")
        return f"background-color: {c}22; color: {c}; font-weight: 700;"

    def _render_overtime(val: str) -> str:
        return "background-color: #FFCCCC;" if val == "Yes" else ""

    # Apply styling on the raw float column, then format for display
    raw_probs = result_df["Leave Prob"].values  # float array

    def _render_leave_prob_float(val: float) -> str:
        c = RISK_COLORS.get(
            "High" if val >= 0.66 else ("Medium" if val >= 0.33 else "Low"),
            "#7F8C8D",
        )
        return f"color: {c}; font-weight: 600;"

    display_df = result_df.copy()
    display_df["Leave Prob"] = display_df["Leave Prob"].map("{:.1%}".format)

    styled = (
        display_df.style
        .map(_render_risk, subset=["Risk Level"])
        .map(_render_overtime, subset=["OverTime"])
    )
    # Apply float-based prob styling by rebuilding a Styler with the raw values
    # via a lambda that re-reads from result_df (pre-format)
    _float_col = result_df["Leave Prob"]

    def _prob_styler(col: pd.Series) -> list[str]:
        return [_render_leave_prob_float(v) for v in _float_col]

    styled = styled.apply(_prob_styler, subset=["Leave Prob"])

    st.dataframe(styled, use_container_width=True, height=420)

    # ── Download button ───────────────────────────────────────────────────────
    csv_data = result_df.to_csv(index=True).encode("utf-8")
    st.download_button(
        label="⬇️ Download as CSV",
        data=csv_data,
        file_name="high_risk_employees.csv",
        mime="text/csv",
        use_container_width=False,
    )
    st.caption(
        f"Showing top 20 highest-risk employees from {len(score_df)} scored. "
        "Scores are live predictions from the ML model."
    )

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
render_footer()
