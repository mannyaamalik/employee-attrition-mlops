"""
dashboard/utils/data_loader.py
===============================
Data loading helpers with Streamlit's ``@st.cache_data`` decorator so that
CSV reads and heavier transformations happen only once per cache TTL.

All public functions are side-effect-free: they read files or compute
derived columns and return DataFrames.  Nothing here touches the API.

Usage
-----
    from dashboard.utils.data_loader import load_raw_data, get_age_groups
    df = load_raw_data()
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_DASHBOARD_DIR = Path(__file__).resolve().parents[2]   # project root
RAW_DATA_PATH: Path = _DASHBOARD_DIR / "data" / "raw" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"

# Age-group bin definitions (shared with chart helpers)
AGE_BINS   = [17, 25, 35, 45, 55, 100]
AGE_LABELS = ["18–25", "26–35", "36–45", "46–55", "56+"]


# ---------------------------------------------------------------------------
# Main loader
# ---------------------------------------------------------------------------

@st.cache_data(ttl=300, show_spinner=False)
def load_raw_data() -> pd.DataFrame:
    """Load and lightly process the IBM HR Analytics dataset.

    Derives:
    - ``Attrition_bin`` (int 0/1) for numeric aggregations.
    - ``AgeGroup`` (categorical) for age-band charts.
    - ``IncomeGroup`` (categorical) for income-band breakdowns.

    Returns:
        Processed DataFrame, cached for 5 minutes.

    Raises:
        FileNotFoundError: If the CSV is not present on disk.
    """
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {RAW_DATA_PATH}.\n"
            "Download from: https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset"
        )

    logger.info("Loading raw HR data from %s", RAW_DATA_PATH)
    df = pd.read_csv(RAW_DATA_PATH)

    # Binary target
    df["Attrition_bin"] = (df["Attrition"] == "Yes").astype(int)

    # Age groups
    df["AgeGroup"] = pd.cut(
        df["Age"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
    )

    # Income quartile bands (for breakdowns)
    df["IncomeGroup"] = pd.qcut(
        df["MonthlyIncome"],
        q=4,
        labels=["Q1 (Low)", "Q2", "Q3", "Q4 (High)"],
        duplicates="drop",
    )

    logger.info("Raw data loaded: %d rows × %d cols", len(df), len(df.columns))
    return df


# ---------------------------------------------------------------------------
# Filter helper
# ---------------------------------------------------------------------------

def apply_sidebar_filters(
    df: pd.DataFrame,
    departments: Optional[list[str]] = None,
    job_roles: Optional[list[str]] = None,
    genders: Optional[list[str]] = None,
    age_range: Optional[tuple[int, int]] = None,
    overtime: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Apply sidebar filter selections to the DataFrame.

    Each argument is a list of selected values (or None to skip that filter).
    Age range is a (min, max) tuple.

    Args:
        df:          Full dataset returned by :func:`load_raw_data`.
        departments: List of selected department names.
        job_roles:   List of selected job roles.
        genders:     List of selected gender values.
        age_range:   ``(min_age, max_age)`` inclusive.
        overtime:    List of ``"Yes"`` / ``"No"`` values.

    Returns:
        Filtered DataFrame (may be empty if filters exclude all rows).
    """
    mask = pd.Series(True, index=df.index)

    if departments:
        mask &= df["Department"].isin(departments)
    if job_roles:
        mask &= df["JobRole"].isin(job_roles)
    if genders:
        mask &= df["Gender"].isin(genders)
    if age_range:
        mask &= df["Age"].between(age_range[0], age_range[1])
    if overtime:
        mask &= df["OverTime"].isin(overtime)

    return df[mask].copy()


# ---------------------------------------------------------------------------
# Domain value lists (used by forms / filter widgets)
# ---------------------------------------------------------------------------

DEPARTMENTS: list[str] = [
    "Human Resources",
    "Research & Development",
    "Sales",
]

JOB_ROLES: list[str] = [
    "Healthcare Representative",
    "Human Resources",
    "Laboratory Technician",
    "Manager",
    "Manufacturing Director",
    "Research Director",
    "Research Scientist",
    "Sales Executive",
    "Sales Representative",
]

EDUCATION_FIELDS: list[str] = [
    "Human Resources",
    "Life Sciences",
    "Marketing",
    "Medical",
    "Other",
    "Technical Degree",
]

MARITAL_STATUSES: list[str] = ["Divorced", "Married", "Single"]

BUSINESS_TRAVEL: list[str] = ["Non-Travel", "Travel_Rarely", "Travel_Frequently"]

SATISFACTION_LABELS: dict[int, str] = {
    1: "1 – Low",
    2: "2 – Medium",
    3: "3 – High",
    4: "4 – Very High",
}
