"""
dashboard/components/charts.py
================================
Reusable Plotly chart factory functions for the Employee Attrition dashboard.

Every function:
- Accepts a pandas DataFrame and returns a ``plotly.graph_objects.Figure``.
- Applies consistent colours from ``dashboard.utils.theme.PALETTE``.
- Sets a minimal ``margin`` and ``height`` so charts fit neatly inside their
  Streamlit columns without extra whitespace.
- Includes hover tooltips with meaningful labels.

Callers render the returned figure with:
    st.plotly_chart(fig, use_container_width=True)

Usage
-----
    from dashboard.components.charts import attrition_by_dept
    fig = attrition_by_dept(df)
    st.plotly_chart(fig, use_container_width=True)
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from dashboard.utils.theme import PALETTE, RISK_COLORS

# ---------------------------------------------------------------------------
# Shared layout defaults
# ---------------------------------------------------------------------------

_LAYOUT_DEFAULTS = dict(
    margin=dict(t=24, b=16, l=8, r=8),
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    font=dict(family="'Segoe UI', sans-serif", size=12),
    hoverlabel=dict(bgcolor="white", font_size=12),
)


# ---------------------------------------------------------------------------
# HR Dashboard charts
# ---------------------------------------------------------------------------

def attrition_by_dept(df: pd.DataFrame, height: int = 320) -> go.Figure:
    """Grouped bar chart: Stayed vs Left counts per Department.

    Args:
        df:     Full (possibly filtered) HR DataFrame with ``Attrition`` column.
        height: Chart pixel height.

    Returns:
        Plotly Figure.
    """
    grp = (
        df.groupby(["Department", "Attrition"])
        .size()
        .reset_index(name="Count")
    )
    fig = px.bar(
        grp,
        x="Department",
        y="Count",
        color="Attrition",
        barmode="group",
        color_discrete_map={"No": PALETTE["primary"], "Yes": PALETTE["danger"]},
        labels={"Count": "Employees", "Attrition": "Attrition"},
        text="Count",
        hover_data={"Department": True, "Attrition": True, "Count": True},
    )
    fig.update_traces(textposition="outside", textfont_size=11)
    fig.update_layout(
        height=height,
        legend_title_text="Attrition",
        **_LAYOUT_DEFAULTS,
    )
    return fig


def attrition_rate_by_role(df: pd.DataFrame, height: int = 360) -> go.Figure:
    """Horizontal bar chart: attrition rate (%) per Job Role, sorted ascending.

    Args:
        df:     Full (possibly filtered) HR DataFrame.
        height: Chart pixel height.

    Returns:
        Plotly Figure.
    """
    grp = (
        df.groupby("JobRole")["Attrition_bin"]
        .agg(["sum", "count"])
        .rename(columns={"sum": "Left", "count": "Total"})
        .assign(Rate=lambda d: (d["Left"] / d["Total"] * 100).round(1))
        .sort_values("Rate", ascending=True)
        .reset_index()
    )
    fig = px.bar(
        grp,
        x="Rate",
        y="JobRole",
        orientation="h",
        color="Rate",
        color_continuous_scale=[PALETTE["success"], PALETTE["warning"], PALETTE["danger"]],
        range_color=[0, 50],
        text=grp["Rate"].map("{:.1f}%".format),
        labels={"Rate": "Attrition Rate (%)", "JobRole": ""},
        custom_data=["Left", "Total"],
    )
    fig.update_traces(
        textposition="outside",
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Rate: %{x:.1f}%<br>"
            "Left: %{customdata[0]} / %{customdata[1]}<extra></extra>"
        ),
    )
    fig.update_layout(
        height=height,
        coloraxis_showscale=False,
        **_LAYOUT_DEFAULTS,
    )
    return fig


def attrition_by_age_group(df: pd.DataFrame, height: int = 300) -> go.Figure:
    """Combo bar + line chart: attrition rate and headcount per Age Group.

    Args:
        df:     Full (possibly filtered) HR DataFrame with ``AgeGroup`` column.
        height: Chart pixel height.

    Returns:
        Plotly Figure.
    """
    grp = (
        df.groupby("AgeGroup", observed=True)["Attrition_bin"]
        .agg(["sum", "count"])
        .rename(columns={"sum": "Left", "count": "Total"})
        .assign(Rate=lambda d: (d["Left"] / d["Total"] * 100).round(1))
        .reset_index()
    )

    fig = go.Figure()
    # Bar: headcount
    fig.add_trace(go.Bar(
        x=grp["AgeGroup"].astype(str),
        y=grp["Total"],
        name="Headcount",
        marker_color=PALETTE["primary_lt"],
        yaxis="y",
        hovertemplate="<b>%{x}</b><br>Headcount: %{y}<extra></extra>",
    ))
    # Line: attrition rate on second y-axis
    fig.add_trace(go.Scatter(
        x=grp["AgeGroup"].astype(str),
        y=grp["Rate"],
        name="Attrition %",
        mode="lines+markers",
        marker=dict(color=PALETTE["danger"], size=8),
        line=dict(color=PALETTE["danger"], width=2),
        yaxis="y2",
        hovertemplate="<b>%{x}</b><br>Attrition rate: %{y:.1f}%<extra></extra>",
    ))
    fig.update_layout(
        height=height,
        yaxis=dict(title="Headcount", showgrid=False),
        yaxis2=dict(
            title="Attrition Rate (%)",
            overlaying="y",
            side="right",
            showgrid=False,
            ticksuffix="%",
        ),
        legend=dict(orientation="h", y=1.08),
        **_LAYOUT_DEFAULTS,
    )
    return fig


def attrition_by_overtime(df: pd.DataFrame, height: int = 300) -> go.Figure:
    """Donut chart: attrition counts split by OverTime (Yes / No).

    Args:
        df:     Full (possibly filtered) HR DataFrame.
        height: Chart pixel height.

    Returns:
        Plotly Figure.
    """
    grp = (
        df.groupby(["OverTime", "Attrition"])
        .size()
        .reset_index(name="Count")
    )
    grp["Label"] = grp["OverTime"] + " OT — " + grp["Attrition"]
    colors = [
        PALETTE["primary_lt"], PALETTE["primary"],
        PALETTE["warning"],    PALETTE["danger"],
    ]
    fig = px.pie(
        grp,
        names="Label",
        values="Count",
        hole=0.5,
        color_discrete_sequence=colors,
    )
    fig.update_traces(
        textinfo="percent+label",
        hovertemplate="<b>%{label}</b><br>Count: %{value}<br>%{percent}<extra></extra>",
    )
    fig.update_layout(
        height=height,
        showlegend=True,
        legend=dict(orientation="h", y=-0.1),
        **_LAYOUT_DEFAULTS,
    )
    return fig


def income_vs_attrition_box(df: pd.DataFrame, height: int = 320) -> go.Figure:
    """Box plot: Monthly Income distribution, Stayed vs Left.

    Args:
        df:     Full (possibly filtered) HR DataFrame.
        height: Chart pixel height.

    Returns:
        Plotly Figure.
    """
    fig = px.box(
        df,
        x="Attrition",
        y="MonthlyIncome",
        color="Attrition",
        color_discrete_map={"No": PALETTE["primary"], "Yes": PALETTE["danger"]},
        labels={"Attrition": "", "MonthlyIncome": "Monthly Income (USD)"},
        points="outliers",
    )
    fig.update_layout(
        height=height,
        showlegend=False,
        **_LAYOUT_DEFAULTS,
    )
    return fig


def job_satisfaction_vs_attrition(df: pd.DataFrame, height: int = 300) -> go.Figure:
    """Bar chart: attrition rate (%) per Job Satisfaction level (1–4).

    Args:
        df:     Full (possibly filtered) HR DataFrame.
        height: Chart pixel height.

    Returns:
        Plotly Figure.
    """
    sat_labels = {1: "1-Low", 2: "2-Medium", 3: "3-High", 4: "4-Very High"}
    grp = (
        df.groupby("JobSatisfaction")["Attrition_bin"]
        .agg(["sum", "count"])
        .rename(columns={"sum": "Left", "count": "Total"})
        .assign(Rate=lambda d: (d["Left"] / d["Total"] * 100).round(1))
        .reset_index()
    )
    grp["Label"] = grp["JobSatisfaction"].map(sat_labels)
    fig = px.bar(
        grp,
        x="Label",
        y="Rate",
        color="Rate",
        color_continuous_scale=[PALETTE["success"], PALETTE["warning"], PALETTE["danger"]],
        range_color=[0, 40],
        text=grp["Rate"].map("{:.1f}%".format),
        labels={"Rate": "Attrition Rate (%)", "Label": "Job Satisfaction"},
        custom_data=["Left", "Total"],
    )
    fig.update_traces(
        textposition="outside",
        hovertemplate=(
            "<b>%{x}</b><br>"
            "Rate: %{y:.1f}%<br>"
            "Left: %{customdata[0]} / %{customdata[1]}<extra></extra>"
        ),
    )
    fig.update_layout(
        height=height,
        coloraxis_showscale=False,
        **_LAYOUT_DEFAULTS,
    )
    return fig


# ---------------------------------------------------------------------------
# Prediction System charts
# ---------------------------------------------------------------------------

def leave_probability_gauge(
    leave_proba: float,
    risk_level: str,
    height: int = 260,
) -> go.Figure:
    """Gauge chart for a single leave-probability prediction.

    Green zone: 0–33%, amber: 33–66%, red: 66–100%.

    Args:
        leave_proba: Float 0.0–1.0.
        risk_level:  ``"Low"``, ``"Medium"``, or ``"High"`` (sets bar color).
        height:      Chart pixel height.

    Returns:
        Plotly Figure.
    """
    pct = round(leave_proba * 100, 1)
    bar_color = RISK_COLORS.get(risk_level, PALETTE["neutral"])

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=pct,
        number={"suffix": "%", "font": {"size": 32, "color": bar_color}},
        title={"text": "Leave Probability", "font": {"size": 14}},
        gauge={
            "axis":  {"range": [0, 100], "ticksuffix": "%", "tickcolor": "#999"},
            "bar":   {"color": bar_color, "thickness": 0.28},
            "bgcolor": "white",
            "borderwidth": 1,
            "bordercolor": "#ddd",
            "steps": [
                {"range": [0,  33], "color": "#D5F5E3"},
                {"range": [33, 66], "color": "#FEF9E7"},
                {"range": [66, 100], "color": "#FADBD8"},
            ],
            "threshold": {
                "line":      {"color": "#333", "width": 3},
                "thickness": 0.75,
                "value":     pct,
            },
        },
    ))
    fig.update_layout(
        height=height,
        margin=dict(t=32, b=0, l=24, r=24),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def probability_bar(
    leave_proba: float,
    height: int = 160,
) -> go.Figure:
    """Horizontal bar chart showing Leave vs Stay probability side-by-side.

    Args:
        leave_proba: Float 0.0–1.0.
        height:      Chart pixel height.

    Returns:
        Plotly Figure.
    """
    stay_proba = 1.0 - leave_proba
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[round(stay_proba * 100, 1)],
        y=["Probability"],
        orientation="h",
        name="Stay",
        marker_color=PALETTE["success"],
        text=[f"Stay {stay_proba*100:.1f}%"],
        textposition="inside",
        insidetextanchor="middle",
        hovertemplate="Stay: %{x:.1f}%<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        x=[round(leave_proba * 100, 1)],
        y=["Probability"],
        orientation="h",
        name="Leave",
        marker_color=PALETTE["danger"],
        text=[f"Leave {leave_proba*100:.1f}%"],
        textposition="inside",
        insidetextanchor="middle",
        hovertemplate="Leave: %{x:.1f}%<extra></extra>",
    ))
    fig.update_layout(
        barmode="stack",
        height=height,
        xaxis=dict(range=[0, 100], ticksuffix="%", showgrid=False),
        yaxis=dict(showticklabels=False),
        showlegend=True,
        legend=dict(orientation="h", y=1.3),
        margin=dict(t=8, b=8, l=8, r=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# ---------------------------------------------------------------------------
# MLOps dashboard charts
# ---------------------------------------------------------------------------

def risk_distribution_donut(
    counts: dict[str, float],
    height: int = 280,
) -> go.Figure:
    """Donut chart for predicted risk-level distribution.

    Args:
        counts: Mapping of ``{"Low": n, "Medium": n, "High": n}``.
        height: Chart pixel height.

    Returns:
        Plotly Figure.
    """
    labels = list(counts.keys())
    values = list(counts.values())
    colors = [RISK_COLORS.get(lbl, PALETTE["neutral"]) for lbl in labels]

    fig = px.pie(
        names=labels,
        values=values,
        hole=0.5,
        color=labels,
        color_discrete_map=RISK_COLORS,
    )
    fig.update_traces(
        textinfo="percent+label",
        hovertemplate="<b>%{label}</b><br>Count: %{value}<br>%{percent}<extra></extra>",
    )
    fig.update_layout(
        height=height,
        showlegend=True,
        legend=dict(orientation="h", y=-0.1),
        **_LAYOUT_DEFAULTS,
    )
    return fig


def outcome_bar(
    stay: float,
    leave: float,
    height: int = 280,
) -> go.Figure:
    """Simple bar chart for Stay vs Leave prediction counts.

    Args:
        stay:   Count of stay predictions.
        leave:  Count of leave predictions.
        height: Chart pixel height.

    Returns:
        Plotly Figure.
    """
    fig = go.Figure([
        go.Bar(
            x=["Stay", "Leave"],
            y=[stay, leave],
            marker_color=[PALETTE["primary"], PALETTE["danger"]],
            text=[int(stay), int(leave)],
            textposition="outside",
            hovertemplate="%{x}: %{y}<extra></extra>",
        )
    ])
    fig.update_layout(
        height=height,
        showlegend=False,
        yaxis=dict(showgrid=True, gridcolor="#eee"),
        **_LAYOUT_DEFAULTS,
    )
    return fig
