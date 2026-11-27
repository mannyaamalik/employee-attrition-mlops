"""
dashboard/pages/2_Prediction_System.py
========================================
Single-employee attrition prediction page.

Layout
------
Left column  — Input form grouped into tabs (Personal / Job / Compensation /
               Experience / Satisfaction) with a "Load Sample Employee" button.
Right column — Results panel (gauge chart, risk badge, probability bar,
               key risk factors, HR action suggestions) shown after prediction.
               A session-state Prediction History table is maintained below.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dashboard.components.api_client import post_predict
from dashboard.components.charts import leave_probability_gauge, probability_bar
from dashboard.utils.data_loader import (
    BUSINESS_TRAVEL,
    DEPARTMENTS,
    EDUCATION_FIELDS,
    JOB_ROLES,
    MARITAL_STATUSES,
    SATISFACTION_LABELS,
)
from dashboard.utils.theme import PALETTE, RISK_COLORS, inject_css, risk_badge_html
from dashboard.components.footer import render_footer

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Prediction System | Attrition MLOps",
    page_icon="🔮",
    layout="wide",
)
inject_css()

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
if "prediction_history" not in st.session_state:
    st.session_state["prediction_history"] = []

if "last_result" not in st.session_state:
    st.session_state["last_result"] = None

if "sample_loaded" not in st.session_state:
    st.session_state["sample_loaded"] = False

# ---------------------------------------------------------------------------
# Sample employee (spec requirement)
# ---------------------------------------------------------------------------
_SAMPLE: dict[str, Any] = {
    "Age":                    28,
    "Gender":                 "Male",
    "MaritalStatus":          "Single",
    "DistanceFromHome":       15,
    "Department":             "Sales",
    "JobRole":                "Sales Representative",
    "JobLevel":               1,
    "OverTime":               True,
    "BusinessTravel":         "Travel_Frequently",
    "MonthlyIncome":          3500,
    "PercentSalaryHike":      11,
    "StockOptionLevel":       0,
    "YearsAtCompany":         3,
    "TotalWorkingYears":      5,
    "NumCompaniesWorked":     3,
    "YearsSinceLastPromotion":2,
    "JobSatisfaction":        2,
    "WorkLifeBalance":        2,
    "EnvironmentSatisfaction":2,
}


def _get_default(key: str, fallback: Any) -> Any:
    """Return sample value when sample is loaded, else the given fallback."""
    if st.session_state.get("sample_loaded"):
        return _SAMPLE.get(key, fallback)
    return fallback


# ---------------------------------------------------------------------------
# Key risk factors logic
# ---------------------------------------------------------------------------

def _risk_factors(payload: dict[str, Any], risk_level: str) -> list[tuple[str, str]]:
    """Derive human-readable risk factors and HR actions from feature values.

    Returns:
        List of ``(factor_description, suggested_action)`` tuples.
        Only factors that are present (flag = True) are included.
    """
    factors: list[tuple[str, str]] = []

    if payload.get("OverTime") == "Yes":
        factors.append((
            "🕐 Employee works overtime regularly",
            "Review workload distribution and consider flex-time or comp days.",
        ))
    if payload.get("JobSatisfaction", 4) <= 2:
        factors.append((
            "😟 Low job satisfaction (≤ 2/4)",
            "Schedule a 1:1 to surface concerns; explore role enrichment or lateral moves.",
        ))
    if payload.get("MonthlyIncome", 10000) < 4000:
        factors.append((
            "💸 Below-median monthly income (< $4,000)",
            "Benchmark compensation against market; consider merit increase or bonus.",
        ))
    if payload.get("YearsAtCompany", 10) < 2:
        factors.append((
            "📅 Short tenure (< 2 years)",
            "Strengthen onboarding, assign a mentor, and set clear 90-day goals.",
        ))
    if payload.get("WorkLifeBalance", 4) <= 2:
        factors.append((
            "⚖️ Poor work-life balance (≤ 2/4)",
            "Audit meeting load; encourage PTO; check for manager support issues.",
        ))
    if payload.get("EnvironmentSatisfaction", 4) <= 2:
        factors.append((
            "🏢 Low environment satisfaction (≤ 2/4)",
            "Gather team pulse feedback; address physical or cultural workplace issues.",
        ))
    if payload.get("NumCompaniesWorked", 0) >= 5:
        factors.append((
            "🏃 High job-hopper pattern (≥ 5 companies)",
            "Focus on engagement and meaningful project assignments to build loyalty.",
        ))
    if payload.get("BusinessTravel") == "Travel_Frequently":
        factors.append((
            "✈️ Frequent business travel",
            "Evaluate travel necessity; offer travel allowances or remote alternatives.",
        ))
    if payload.get("StockOptionLevel", 2) == 0:
        factors.append((
            "📈 No stock options",
            "Review eligibility for equity participation; align long-term incentives.",
        ))

    # If no flags triggered but it's still High risk, add a generic entry
    if not factors and risk_level == "High":
        factors.append((
            "⚠️ Multiple compounding factors",
            "Conduct a comprehensive engagement survey and manager review.",
        ))

    return factors


# ---------------------------------------------------------------------------
# Page title
# ---------------------------------------------------------------------------
st.title("🔮 Attrition Prediction System")
st.caption(
    "Enter an employee's details to receive a live risk score from the ML model. "
    "Required fields are marked; all others default to population medians."
)

# ---------------------------------------------------------------------------
# Two-column layout: form | results
# ---------------------------------------------------------------------------
form_col, result_col = st.columns([1, 1], gap="large")

# ═══════════════════════════════════════════════════════════════════════════
# LEFT COLUMN — Input form
# ═══════════════════════════════════════════════════════════════════════════
with form_col:
    # Sample-load button (outside the form so it re-runs immediately)
    if st.button(
        "👤 Load Sample Employee",
        help="Fills the form with a high-risk example (Age 28, Sales Rep, OverTime Yes, low satisfaction)",
        use_container_width=True,
    ):
        st.session_state["sample_loaded"] = True
        st.rerun()

    if st.session_state.get("sample_loaded"):
        st.info("📋 Sample employee loaded — click **Predict Attrition** to score them.")

    with st.form("predict_form", clear_on_submit=False):
        tab_personal, tab_job, tab_comp, tab_exp, tab_sat = st.tabs([
            "👤 Personal", "💼 Job", "💰 Compensation", "📆 Experience", "😊 Satisfaction"
        ])

        # ── Personal ─────────────────────────────────────────────────────────
        with tab_personal:
            age = st.slider(
                "Age", 18, 60,
                value=_get_default("Age", 35),
                help="Employee age in years (18–60).",
            )
            gender = st.selectbox(
                "Gender",
                ["Female", "Male"],
                index=["Female", "Male"].index(_get_default("Gender", "Male")),
                help="Employee gender as recorded in HR systems.",
            )
            marital_status = st.selectbox(
                "Marital Status",
                MARITAL_STATUSES,
                index=MARITAL_STATUSES.index(_get_default("MaritalStatus", "Single")),
                help="Current marital status. Single employees tend to have higher attrition.",
            )
            distance = st.slider(
                "Distance From Home (km)", 1, 60,
                value=_get_default("DistanceFromHome", 10),
                help="Commute distance in kilometres. Longer commutes are linked to higher attrition.",
            )

        # ── Job ───────────────────────────────────────────────────────────────
        with tab_job:
            department = st.selectbox(
                "Department",
                DEPARTMENTS,
                index=DEPARTMENTS.index(_get_default("Department", "Research & Development")),
                help="The department the employee works in.",
            )
            job_role = st.selectbox(
                "Job Role",
                JOB_ROLES,
                index=JOB_ROLES.index(_get_default("JobRole", "Research Scientist")),
                help="Specific job role. Sales Representatives and Lab Technicians have the highest historical attrition.",
            )
            job_level = st.select_slider(
                "Job Level",
                options=[1, 2, 3, 4, 5],
                value=_get_default("JobLevel", 2),
                format_func=lambda v: {
                    1: "1 – Entry", 2: "2 – Junior", 3: "3 – Mid",
                    4: "4 – Senior", 5: "5 – Executive"
                }[v],
                help="Seniority level 1 (Entry-level) to 5 (Executive). Higher levels correlate with lower attrition.",
            )
            overtime = st.toggle(
                "Works OverTime",
                value=_get_default("OverTime", False),
                help="Whether the employee regularly works beyond standard hours. One of the strongest attrition predictors.",
            )
            business_travel = st.selectbox(
                "Business Travel",
                BUSINESS_TRAVEL,
                index=BUSINESS_TRAVEL.index(_get_default("BusinessTravel", "Travel_Rarely")),
                help="Frequency of work-related travel. Frequent travel is associated with higher attrition.",
            )

        # ── Compensation ──────────────────────────────────────────────────────
        with tab_comp:
            monthly_income = st.number_input(
                "Monthly Income (USD)", min_value=1000, max_value=20000, step=250,
                value=_get_default("MonthlyIncome", 6500),
                help="Gross monthly income in USD. Employees earning below $4,000/month have significantly higher attrition rates.",
            )
            pct_hike = st.slider(
                "Last Salary Hike (%)", 11, 25,
                value=_get_default("PercentSalaryHike", 15),
                help="Percentage salary increase at the last review cycle (11–25%). Low hikes may indicate low performance or budget constraints.",
            )
            stock_option = st.select_slider(
                "Stock Option Level", options=[0, 1, 2, 3],
                value=_get_default("StockOptionLevel", 1),
                format_func=lambda v: f"Level {v}" + (" (none)" if v == 0 else ""),
                help="Level of stock option participation: 0 = no options, 3 = maximum. Options are a retention mechanism.",
            )

        # ── Experience ────────────────────────────────────────────────────────
        with tab_exp:
            years_company = st.slider(
                "Years at Company", 0, 40,
                value=_get_default("YearsAtCompany", 5),
                help="Number of years the employee has worked at this company. Employees with < 2 years tenure are significantly more likely to leave.",
            )
            total_working = st.slider(
                "Total Working Years", 0, 40,
                value=_get_default("TotalWorkingYears", 8),
                help="Total years of professional work experience across all employers.",
            )
            num_companies = st.slider(
                "Companies Worked At", 0, 10,
                value=_get_default("NumCompaniesWorked", 2),
                help="Total number of companies the employee has worked at (including current). High values may indicate job-hopping tendencies.",
            )
            yrs_since_promo = st.slider(
                "Years Since Last Promotion", 0, 20,
                value=_get_default("YearsSinceLastPromotion", 2),
                help="Years elapsed since the employee's last promotion. Long gaps may indicate stagnation.",
            )

        # ── Satisfaction ──────────────────────────────────────────────────────
        with tab_sat:
            job_sat = st.select_slider(
                "Job Satisfaction",
                options=[1, 2, 3, 4],
                value=_get_default("JobSatisfaction", 3),
                format_func=SATISFACTION_LABELS.get,
                help="Overall satisfaction with the job role. Ratings of 1–2 are strong attrition predictors.",
            )
            wlb = st.select_slider(
                "Work-Life Balance",
                options=[1, 2, 3, 4],
                value=_get_default("WorkLifeBalance", 3),
                format_func=SATISFACTION_LABELS.get,
                help="Perceived balance between professional demands and personal life (1=Bad, 4=Best).",
            )
            env_sat = st.select_slider(
                "Environment Satisfaction",
                options=[1, 2, 3, 4],
                value=_get_default("EnvironmentSatisfaction", 3),
                format_func=SATISFACTION_LABELS.get,
                help="Satisfaction with the physical and cultural work environment (1=Low, 4=Very High).",
            )

        # ── Submit ────────────────────────────────────────────────────────────
        submitted = st.form_submit_button(
            "🔍 Predict Attrition Risk",
            use_container_width=True,
            type="primary",
        )

# ═══════════════════════════════════════════════════════════════════════════
# LEFT COLUMN — Prediction logic (runs outside the form block)
# ═══════════════════════════════════════════════════════════════════════════
if submitted:
    payload: dict[str, Any] = {
        "Age":                    int(age),
        "Gender":                 gender,
        "MaritalStatus":          marital_status,
        "DistanceFromHome":       int(distance),
        "Department":             department,
        "JobRole":                job_role,
        "JobLevel":               int(job_level),
        "OverTime":               "Yes" if overtime else "No",
        "BusinessTravel":         business_travel,
        "MonthlyIncome":          int(monthly_income),
        "PercentSalaryHike":      int(pct_hike),
        "StockOptionLevel":       int(stock_option),
        "YearsAtCompany":         int(years_company),
        "TotalWorkingYears":      int(total_working),
        "NumCompaniesWorked":     int(num_companies),
        "YearsSinceLastPromotion":int(yrs_since_promo),
        "JobSatisfaction":        int(job_sat),
        "WorkLifeBalance":        int(wlb),
        "EnvironmentSatisfaction":int(env_sat),
    }

    with result_col:
        with st.spinner("Calling prediction API…"):
            result, error = post_predict(payload)

    if error:
        with result_col:
            st.error(f"**Prediction failed**\n\n{error}")
        # Fallback: try local model
        try:
            from src.predict import load_model, predict as local_predict
            _model = load_model()
            _r = local_predict(payload, model=_model)
            result = {
                "risk_level":        _r.risk_level,
                "leave_probability": _r.leave_proba,
                "stay_probability":  _r.stay_proba,
                "prediction":        _r.prediction,
                "outcome":           "Leave" if _r.prediction == 1 else "Stay",
                "leave_percent":     f"{_r.leave_proba*100:.1f}%",
                "stay_percent":      f"{_r.stay_proba*100:.1f}%",
            }
            with result_col:
                st.warning("⚠️ Using local model (API offline).")
        except Exception as local_err:
            logger.error("Local model fallback failed: %s", local_err)
            result = None

    if result:
        st.session_state["last_result"] = {"payload": payload, "result": result}
        # Append to history
        st.session_state["prediction_history"].insert(0, {
            "Time":        datetime.now().strftime("%H:%M:%S"),
            "Age":         payload["Age"],
            "JobRole":     payload["JobRole"],
            "OverTime":    payload["OverTime"],
            "Risk Level":  result["risk_level"],
            "Leave Prob":  f"{result['leave_probability']*100:.1f}%",
            "Outcome":     result["outcome"],
        })
        # Keep at most 50 entries in history
        st.session_state["prediction_history"] = st.session_state["prediction_history"][:50]
        # Clear sample flag
        st.session_state["sample_loaded"] = False

# ═══════════════════════════════════════════════════════════════════════════
# RIGHT COLUMN — Results panel
# ═══════════════════════════════════════════════════════════════════════════
with result_col:
    last = st.session_state.get("last_result")

    if last is None:
        st.markdown(
            """
            <div style="
                background: #F0F2F6;
                border-radius: 12px;
                padding: 40px;
                text-align: center;
                color: #7F8C8D;
                min-height: 300px;
                display: flex;
                flex-direction: column;
                justify-content: center;
            ">
                <div style="font-size:3rem">🔮</div>
                <div style="font-size:1.1rem;margin-top:12px;font-weight:600">
                    Results will appear here
                </div>
                <div style="font-size:.9rem;margin-top:8px">
                    Fill in the form and click <strong>Predict Attrition Risk</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        res      = last["result"]
        pld      = last["payload"]
        risk     = res["risk_level"]
        leave_p  = res["leave_probability"]
        stay_p   = res["stay_probability"]
        outcome  = res["outcome"]
        risk_clr = RISK_COLORS.get(risk, PALETTE["neutral"])

        st.markdown("### Prediction Result")

        # ── Risk badge + summary ───────────────────────────────────────────
        st.markdown(
            f"<div style='text-align:center;margin-bottom:8px'>"
            f"<span style='font-size:1rem;color:#666'>Risk Level</span><br>"
            f"<span style='font-size:2.8rem;font-weight:800;color:{risk_clr}'>{risk}</span>"
            f"&nbsp;&nbsp;{risk_badge_html(risk)}"
            f"</div>",
            unsafe_allow_html=True,
        )

        # ── Gauge chart ────────────────────────────────────────────────────
        st.plotly_chart(
            leave_probability_gauge(leave_p, risk),
            use_container_width=True,
        )

        # ── Probability text + bar ─────────────────────────────────────────
        danger_color  = PALETTE["danger"]
        success_color = PALETTE["success"]
        st.markdown(
            f"<div style='text-align:center;font-size:1.05rem;font-weight:600;"
            f"color:#1E1E2E'>"
            f"Leave: <span style='color:{danger_color}'>{leave_p*100:.1f}%</span>"
            f"&nbsp;|&nbsp;"
            f"Stay: <span style='color:{success_color}'>{stay_p*100:.1f}%</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
        st.plotly_chart(probability_bar(leave_p), use_container_width=True)

        # ── Risk interpretation banner ─────────────────────────────────────
        if risk == "Low":
            st.success(
                "🟢 **Low Risk** — This employee is unlikely to leave.  \n"
                "Probability below the 33% threshold. Continue current engagement practices."
            )
        elif risk == "Medium":
            st.warning(
                "🟡 **Medium Risk** — Moderate attrition risk (33–66%).  \n"
                "Consider scheduling a retention-focused check-in."
            )
        else:
            st.error(
                "🔴 **High Risk** — High attrition probability (≥ 66%).  \n"
                "Immediate retention action is recommended. See factors below."
            )

        # ── Key risk factors ───────────────────────────────────────────────
        factors = _risk_factors(pld, risk)
        if factors:
            with st.expander("🔍 Key Risk Factors & HR Actions", expanded=(risk == "High")):
                for factor, action in factors:
                    st.markdown(f"**{factor}**")
                    if risk in ("High", "Medium"):
                        st.markdown(
                            f"<div style='margin-left:16px;color:#555;"
                            f"font-size:.9rem'>💡 {action}</div>",
                            unsafe_allow_html=True,
                        )
                    st.markdown("")

        # ── Full payload / response ────────────────────────────────────────
        with st.expander("🔧 Raw API Payload & Response", expanded=False):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Payload sent:**")
                st.json(pld)
            with c2:
                st.markdown("**Response received:**")
                st.json(res)

# ---------------------------------------------------------------------------
# Prediction History (session-state table)
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("### 📋 Prediction History (this session)")

history = st.session_state.get("prediction_history", [])
if not history:
    st.info("No predictions yet — make a prediction above to see history here.")
else:
    import pandas as pd

    hist_df = pd.DataFrame(history)

    # Colour-code Risk Level column
    def _style_risk(val: str) -> str:
        c = RISK_COLORS.get(val, "#7F8C8D")
        return f"background-color: {c}22; color: {c}; font-weight: 700;"

    def _style_overtime(val: str) -> str:
        return "background-color: #FFCCCC;" if val == "Yes" else ""

    styled_hist = (
        hist_df.style
        .map(_style_risk, subset=["Risk Level"])
        .map(_style_overtime, subset=["OverTime"])
    )
    st.dataframe(styled_hist, use_container_width=True, height=min(380, 60 + len(hist_df) * 36))

    # Clear history button
    if st.button("🗑️ Clear History"):
        st.session_state["prediction_history"] = []
        st.session_state["last_result"] = None
        st.rerun()

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
render_footer()
