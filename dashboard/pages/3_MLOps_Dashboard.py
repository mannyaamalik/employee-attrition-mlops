"""
dashboard/pages/3_MLOps_Dashboard.py
======================================
MLOps monitoring page — model status, performance metrics, MLflow model
comparison, live Prometheus telemetry (auto-refreshed), and drift monitoring.

Layout (top → bottom)
---------------------
1. Status KPI row  — Model Name, Version/Alias, Stage badge, API Health,
                     Total Requests.
2. Performance cards — Accuracy, Precision, Recall, F1, ROC-AUC.
3. MLflow model comparison — table + grouped bar chart of all runs.
4. Live API metrics (st.fragment, 10 s auto-refresh) — latency, error rate,
   risk-level pie, stay/leave bar.
5. Quick links — MLflow UI, Grafana, API /docs.
6. Drift monitoring — PSI gauge, feature table, link to HTML report.

Environment variables read (all via api_client / os.environ):
  API_URL               → FastAPI base URL          (default localhost:8000)
  MLFLOW_TRACKING_URI   → MLflow tracking server    (default file:./mlruns)
  MLFLOW_UI_URL         → MLflow UI URL             (default localhost:5000)
  GRAFANA_URL           → Grafana URL               (default localhost:3000)
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dashboard.components.api_client import (
    API_BASE_URL,
    API_DOCS_URL,
    GRAFANA_URL,
    MLFLOW_UI_URL,
    get_drift_report,
    get_metrics_text,
    get_model_info,
)
from dashboard.components.cards import api_status_indicator, kpi_card, kpi_row
from dashboard.components.charts import (
    outcome_bar,
    risk_distribution_donut,
)
from dashboard.utils.theme import PALETTE, RISK_COLORS, inject_css, risk_badge_html
from dashboard.components.footer import render_footer

logger = logging.getLogger(__name__)

MLFLOW_TRACKING_URI: str = os.environ.get("MLFLOW_TRACKING_URI", "file:./mlruns")

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="MLOps Dashboard | Attrition MLOps",
    page_icon="⚙️",
    layout="wide",
)
inject_css()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_prom(text: str, metric: str, labels: dict | None = None) -> float:
    """Sum matching Prometheus counter/gauge lines from raw exposition text."""
    total = 0.0
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        if not line.startswith(metric):
            continue
        if labels and not all(f'{k}="{v}"' in line for k, v in labels.items()):
            continue
        try:
            total += float(line.rsplit(" ", 1)[-1])
        except ValueError:
            pass
    return total


def _stage_badge(alias: str) -> str:
    color = PALETTE["success"] if alias.lower() in ("production", "champion") else PALETTE["warning"]
    return (
        f'<span style="background:{color};color:white;padding:2px 10px;'
        f'border-radius:12px;font-size:.8rem;font-weight:700">'
        f'{alias.upper()}</span>'
    )


@st.cache_data(ttl=15, show_spinner=False)
def _fetch_prom() -> str | None:
    return get_metrics_text()


@st.cache_data(ttl=120, show_spinner=False)
def _fetch_mlflow_runs() -> pd.DataFrame:
    """Load all MLflow runs from the experiment; return empty DF if unavailable."""
    try:
        import mlflow
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        client = mlflow.tracking.MlflowClient()
        exp = client.get_experiment_by_name("employee-attrition")
        if exp is None:
            return pd.DataFrame()
        runs = client.search_runs(
            experiment_ids=[exp.experiment_id],
            order_by=["metrics.roc_auc DESC"],
            max_results=20,
        )
        rows = []
        for r in runs:
            rows.append({
                "run_id":      r.info.run_id[:8],
                "model":       r.data.params.get("model", r.data.tags.get("mlflow.runName", "—")),
                "accuracy":    r.data.metrics.get("accuracy",      None),
                "precision":   r.data.metrics.get("precision_bin", None),
                "recall":      r.data.metrics.get("recall_bin",    None),
                "f1":          r.data.metrics.get("f1_bin",        None),
                "roc_auc":     r.data.metrics.get("roc_auc",       None),
                "status":      r.info.status,
            })
        return pd.DataFrame(rows)
    except Exception as exc:
        logger.warning("MLflow unavailable: %s", exc)
        return pd.DataFrame()


# ===========================================================================
# Page header
# ===========================================================================
st.title("⚙️ MLOps Dashboard")
st.caption(f"API: `{API_BASE_URL}`  ·  MLflow: `{MLFLOW_TRACKING_URI}`")
st.markdown("---")

# ===========================================================================
# SECTION 1 — Status KPI row
# ===========================================================================
st.markdown("### 🟢 Service Status")

model_info = get_model_info()
prom_text  = _fetch_prom()
health_ok  = model_info is not None   # if /model-info responds, API is up

total_http = _parse_prom(prom_text, "attrition_http_requests_total") if prom_text else 0.0

if model_info:
    reg_name  = model_info.get("registered_model_name", "—")
    alias     = model_info.get("alias", "—")
    model_type= model_info.get("model_type", "—")
    api_ver   = model_info.get("api_version", "—")
else:
    reg_name = alias = model_type = api_ver = "—"

cols_status = st.columns(5)
with cols_status[0]:
    kpi_card("Model Name",       reg_name,   icon="📦")
with cols_status[1]:
    kpi_card("Alias / Stage",    alias,      icon="🏷️")
with cols_status[2]:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-value" style="font-size:1.2rem">'
        f'{_stage_badge(alias) if alias != "—" else "—"}'
        f'</div><div class="kpi-label">🎯 Stage</div></div>',
        unsafe_allow_html=True,
    )
with cols_status[3]:
    kpi_card(
        "API Health",
        "✅ Online" if health_ok else "❌ Offline",
        delta="model ready" if (model_info or {}).get("model_type") else "",
        icon="🌐",
    )
with cols_status[4]:
    kpi_card("Total Requests", f"{int(total_http):,}", icon="📊")

st.markdown("---")

# ===========================================================================
# SECTION 2 — Model performance metrics
# ===========================================================================
st.markdown("### 📈 Model Performance")

# Try to get metrics from /model-info first; fall back to evaluating locally
_perf: dict[str, Any] = {}
if model_info:
    _perf = model_info.get("metrics", {})

if not _perf:
    # Try loading evaluate results from latest MLflow run
    _mlf_df = _fetch_mlflow_runs()
    if not _mlf_df.empty:
        best_row = _mlf_df.iloc[0]
        _perf = {
            "accuracy":  best_row.get("accuracy"),
            "precision": best_row.get("precision"),
            "recall":    best_row.get("recall"),
            "f1":        best_row.get("f1"),
            "roc_auc":   best_row.get("roc_auc"),
        }

def _fmt_metric(v: Any) -> str:
    if v is None:
        return "—"
    try:
        return f"{float(v):.3f}"
    except (TypeError, ValueError):
        return str(v)

perf_cols = st.columns(5)
_perf_items = [
    ("Accuracy",  _perf.get("accuracy"),  "🎯"),
    ("Precision", _perf.get("precision") or _perf.get("precision_bin"), "🔬"),
    ("Recall",    _perf.get("recall")    or _perf.get("recall_bin"),    "📡"),
    ("F1 Score",  _perf.get("f1")        or _perf.get("f1_bin"),        "⚖️"),
    ("ROC-AUC",   _perf.get("roc_auc"),  "📉"),
]
for col, (label, val, icon) in zip(perf_cols, _perf_items):
    with col:
        kpi_card(label, _fmt_metric(val), icon=icon)

if not _perf:
    st.info(
        "Performance metrics are not yet available.  \n"
        "Run `python -m src.evaluate --log-mlflow` to log them, "
        "or expose them through the `/model-info` endpoint.",
        icon="ℹ️",
    )

st.markdown("---")

# ===========================================================================
# SECTION 3 — MLflow model comparison
# ===========================================================================
st.markdown("### 🔬 MLflow Model Comparison")

mlf_df = _fetch_mlflow_runs()

if mlf_df.empty:
    st.info(
        f"No MLflow runs found at `{MLFLOW_TRACKING_URI}`.  \n"
        "Train models first:  \n"
        "```bash\npython -m src.train --model all --log-mlflow\n```  \n"
        f"Then open the [MLflow UI]({MLFLOW_UI_URL}) to explore runs.",
        icon="📭",
    )
else:
    # Determine which run is the production model by matching alias/model_type
    prod_model_type = (model_info or {}).get("model_type", "")

    def _is_prod(row: pd.Series) -> bool:
        return prod_model_type.lower() in row.get("model", "").lower()

    mlf_df["Production"] = mlf_df.apply(_is_prod, axis=1)

    # ── Table ──────────────────────────────────────────────────────────────
    display_df = mlf_df.drop(columns=["status"], errors="ignore").copy()
    for col in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        if col in display_df.columns:
            display_df[col] = display_df[col].map(
                lambda v: f"{v:.4f}" if pd.notna(v) else "—"
            )

    def _highlight_prod(row: pd.Series):
        bg = f"background-color: {PALETTE['primary_lt']};" if row.get("Production") else ""
        return [bg] * len(row)

    styled = display_df.style.apply(_highlight_prod, axis=1)
    st.dataframe(styled, use_container_width=True, height=min(380, 50 + len(mlf_df) * 38))
    st.caption(
        f"🔵 Highlighted row = current production model ({prod_model_type or 'unknown'}).  "
        f"Sorted by ROC-AUC desc."
    )

    # ── Grouped bar chart ──────────────────────────────────────────────────
    metric_cols = [c for c in ["accuracy", "precision", "recall", "f1", "roc_auc"]
                   if c in mlf_df.columns]
    if metric_cols and not mlf_df[metric_cols].dropna(how="all").empty:
        melted = mlf_df[["model"] + metric_cols].melt(
            id_vars="model", var_name="Metric", value_name="Score"
        )
        melted = melted.dropna(subset=["Score"])

        fig_cmp = px.bar(
            melted,
            x="Metric",
            y="Score",
            color="model",
            barmode="group",
            text=melted["Score"].map(lambda v: f"{v:.3f}" if pd.notna(v) else ""),
            labels={"Score": "Score", "model": "Model"},
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig_cmp.update_traces(textposition="outside", textfont_size=10)
        fig_cmp.update_layout(
            height=360,
            yaxis=dict(range=[0, 1.08]),
            legend_title_text="Model",
            margin=dict(t=24, b=16, l=8, r=8),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_cmp, use_container_width=True)

st.markdown("---")

# ===========================================================================
# SECTION 4 — Live API metrics (auto-refresh every 10 s via st.fragment)
# ===========================================================================
st.markdown("### 📡 Live API Metrics")


@st.fragment(run_every=10)
def _live_metrics() -> None:
    """Auto-refreshing fragment: re-fetches /metrics every 10 seconds."""
    _st = time.time()
    text = get_metrics_text()
    elapsed = round((time.time() - _st) * 1000, 1)

    if text is None:
        st.warning(
            f"Cannot reach `{API_BASE_URL}/metrics`.  \n"
            "Start the FastAPI server and make some predictions to populate metrics.",
            icon="⚠️",
        )
        return

    # Parse
    total_req    = _parse_prom(text, "attrition_http_requests_total")
    predict_req  = _parse_prom(text, "attrition_prediction_requests_total")
    error_cnt    = _parse_prom(text, "attrition_prediction_errors_total")
    low_cnt      = _parse_prom(text, "attrition_prediction_by_risk_total", {"risk_level": "Low"})
    med_cnt      = _parse_prom(text, "attrition_prediction_by_risk_total", {"risk_level": "Medium"})
    high_cnt     = _parse_prom(text, "attrition_prediction_by_risk_total", {"risk_level": "High"})
    leave_cnt    = _parse_prom(text, "attrition_prediction_label_total",   {"label": "leave"})
    stay_cnt     = _parse_prom(text, "attrition_prediction_label_total",   {"label": "stay"})
    model_loaded = _parse_prom(text, "attrition_model_loaded")

    # Average latency from histogram sum/count
    lat_sum      = _parse_prom(text, "attrition_http_request_duration_seconds_sum")
    lat_count    = _parse_prom(text, "attrition_http_request_duration_seconds_count")
    avg_latency  = (lat_sum / lat_count * 1000) if lat_count > 0 else 0.0
    error_rate   = (error_cnt / max(predict_req, 1)) * 100

    # KPI strip
    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
    with mc1:
        kpi_card("HTTP Requests",   f"{int(total_req):,}",     icon="🌐")
    with mc2:
        kpi_card("Predictions",     f"{int(predict_req):,}",   icon="🔮")
    with mc3:
        kpi_card(
            "Avg Latency",
            f"{avg_latency:.1f} ms",
            delta="⚠️ slow" if avg_latency > 500 else "✅ fast",
            delta_direction="up" if avg_latency > 500 else "down",
            icon="⏱️",
        )
    with mc4:
        kpi_card(
            "Error Rate",
            f"{error_rate:.1f}%",
            delta="errors" if error_cnt > 0 else "clean",
            delta_direction="up" if error_cnt > 0 else "neutral",
            icon="⚠️",
        )
    with mc5:
        kpi_card("Model Loaded", "✅ Yes" if model_loaded >= 1 else "❌ No", icon="🧠")

    # Charts
    chart_c1, chart_c2 = st.columns(2)
    with chart_c1:
        st.markdown('<div class="section-header">Predictions by Risk Level</div>',
                    unsafe_allow_html=True)
        counts = {"Low": low_cnt, "Medium": med_cnt, "High": high_cnt}
        if sum(counts.values()) > 0:
            st.plotly_chart(
                risk_distribution_donut(counts),
                use_container_width=True,
            )
        else:
            st.info(
                "No predictions recorded yet.  \n"
                "Use the **Prediction System** page to make predictions.",
                icon="💡",
            )

    with chart_c2:
        st.markdown('<div class="section-header">Predicted Outcome: Stay vs Leave</div>',
                    unsafe_allow_html=True)
        if stay_cnt + leave_cnt > 0:
            st.plotly_chart(
                outcome_bar(stay_cnt, leave_cnt),
                use_container_width=True,
            )
        else:
            st.info("No predictions recorded yet.", icon="💡")

    st.caption(
        f"Auto-refreshes every 10 s  ·  Last fetch: {elapsed} ms  ·  "
        f"Cached for 15 s"
    )

    with st.expander("🔍 Raw Prometheus /metrics output"):
        st.code(text, language="text")


_live_metrics()

st.markdown("---")

# ===========================================================================
# SECTION 5 — Quick links
# ===========================================================================
st.markdown("### 🔗 Quick Links")

link_c1, link_c2, link_c3 = st.columns(3)
with link_c1:
    st.markdown(
        f"""
        <a href="{MLFLOW_UI_URL}" target="_blank"
           style="display:block;padding:14px 20px;border-radius:10px;
                  background:{PALETTE['primary']};color:white;text-align:center;
                  text-decoration:none;font-weight:700;font-size:1rem;">
            🧪 Open MLflow UI
        </a>
        """,
        unsafe_allow_html=True,
    )
    st.caption(f"`{MLFLOW_UI_URL}`")

with link_c2:
    st.markdown(
        f"""
        <a href="{GRAFANA_URL}" target="_blank"
           style="display:block;padding:14px 20px;border-radius:10px;
                  background:#E04E2A;color:white;text-align:center;
                  text-decoration:none;font-weight:700;font-size:1rem;">
            📊 Open Grafana
        </a>
        """,
        unsafe_allow_html=True,
    )
    st.caption(f"`{GRAFANA_URL}`")

with link_c3:
    st.markdown(
        f"""
        <a href="{API_DOCS_URL}" target="_blank"
           style="display:block;padding:14px 20px;border-radius:10px;
                  background:#2ECC71;color:white;text-align:center;
                  text-decoration:none;font-weight:700;font-size:1rem;">
            📖 API Docs (/docs)
        </a>
        """,
        unsafe_allow_html=True,
    )
    st.caption(f"`{API_DOCS_URL}`")

st.markdown("---")

# ===========================================================================
# SECTION 6 — Drift monitoring
# ===========================================================================
st.markdown("### 🔬 Data Drift Monitoring")
st.caption(
    "PSI (Population Stability Index) + KS/chi-square tests comparing recent "
    "predictions against the training distribution."
)

btn_col, _ = st.columns([1, 3])
with btn_col:
    run_drift = st.button("🔄 Run Drift Check", use_container_width=True)

if run_drift:
    with st.spinner("Computing drift…  (this may take a few seconds)"):
        drift = get_drift_report()

    if drift is None:
        st.warning(
            "Could not reach the drift endpoint. Ensure the API is running.",
            icon="⚠️",
        )
    elif drift.get("status") == "insufficient_data":
        st.info(
            f"**{drift.get('message', 'Not enough logged predictions yet.')}**  \n\n"
            "Make at least 50 predictions via the **Prediction System** page, then retry.",
            icon="📊",
        )
    else:
        overall_status = drift.get("overall_status", "ok")
        overall_psi    = drift.get("overall_psi", 0.0)
        drifted        = drift.get("drifted_features", 0)
        n_ref          = drift.get("n_reference", 0)
        n_cur          = drift.get("n_current", 0)

        # ── Overall gauge ──────────────────────────────────────────────────
        gauge_color = {
            "ok":       PALETTE["success"],
            "warning":  PALETTE["warning"],
            "critical": PALETTE["danger"],
        }.get(overall_status, PALETTE["neutral"])

        gc1, gc2 = st.columns([1, 2])
        with gc1:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=round(overall_psi, 4),
                number={"font": {"size": 28, "color": gauge_color}, "valueformat": ".4f"},
                title={"text": "Overall PSI Score", "font": {"size": 14}},
                gauge={
                    "axis":  {"range": [0, 0.30], "tickformat": ".2f"},
                    "bar":   {"color": gauge_color, "thickness": 0.28},
                    "steps": [
                        {"range": [0,    0.10], "color": "#D5F5E3"},
                        {"range": [0.10, 0.25], "color": "#FEF9E7"},
                        {"range": [0.25, 0.30], "color": "#FADBD8"},
                    ],
                    "threshold": {
                        "line":      {"color": "#333", "width": 3},
                        "thickness": 0.75,
                        "value":     overall_psi,
                    },
                },
            ))
            fig_gauge.update_layout(
                height=240,
                margin=dict(t=32, b=0, l=24, r=24),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

        with gc2:
            status_fn_map = {"ok": st.success, "warning": st.warning, "critical": st.error}
            status_fn_map.get(overall_status, st.info)(
                f"**Drift Status: {overall_status.upper()}**  \n"
                f"Mean PSI: `{overall_psi:.4f}`  ·  "
                f"Drifted features: **{drifted}**  ·  "
                f"Reference rows: {n_ref:,}  ·  Current rows: {n_cur:,}"
            )
            st.markdown(
                "| PSI Range | Status | Meaning |\n"
                "|---|---|---|\n"
                "| < 0.10 | ✅ OK | Stable |\n"
                "| 0.10–0.25 | ⚠️ Warning | Monitor closely |\n"
                "| ≥ 0.25 | 🚨 Critical | Retrain the model |"
            )

        # ── Feature table ──────────────────────────────────────────────────
        features = drift.get("features", [])
        if features:
            feat_df = pd.DataFrame(features)[
                ["feature", "test", "psi", "statistic", "p_value", "status",
                 "n_ref", "n_cur"]
            ].rename(columns={
                "feature":   "Feature",
                "test":      "Test",
                "psi":       "PSI",
                "statistic": "Statistic",
                "p_value":   "p-value",
                "status":    "Status",
                "n_ref":     "N Ref",
                "n_cur":     "N Current",
            }).sort_values("PSI", ascending=False)

            status_colors_map = {
                "ok":       PALETTE["success"],
                "warning":  PALETTE["warning"],
                "critical": PALETTE["danger"],
            }

            def _drift_style(val: str) -> str:
                c = status_colors_map.get(val, PALETTE["neutral"])
                return f"background-color: {c}22; color: {c}; font-weight: 700;"

            st.dataframe(
                feat_df.style.map(_drift_style, subset=["Status"])
                             .format({"PSI": "{:.4f}", "Statistic": "{:.4f}",
                                      "p-value": "{:.4f}"}),
                use_container_width=True,
                height=min(400, 56 + len(feat_df) * 36),
            )

        if drift.get("html_report"):
            st.markdown(
                f"📄 HTML report saved to: `{drift['html_report']}`  \n"
                "Open it in your browser for the full visual report."
            )
else:
    # Placeholder when drift hasn't been run yet
    st.markdown(
        f"""
        <div style="background:{PALETTE['bg_alt']};border-radius:10px;padding:28px 24px;
             text-align:center;color:{PALETTE['neutral']}">
            <div style="font-size:2.4rem">🔬</div>
            <div style="font-size:1rem;font-weight:600;margin-top:8px">
                Drift report not yet computed
            </div>
            <div style="font-size:.9rem;margin-top:4px">
                Click <strong>Run Drift Check</strong> above to compare recent
                predictions against the training distribution.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
render_footer()
