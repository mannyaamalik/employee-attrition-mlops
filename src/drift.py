"""
drift.py
========
Data-drift monitoring for the employee-attrition prediction service.

Architecture
------------
1. **Prediction logger** — every call to the FastAPI ``/predict`` endpoint
   appends a row to a local SQLite database (``data/drift_log.db``).
   Storing raw feature values allows us to compare the live distribution
   against the training reference at any time.

2. **Drift detector** — compares the most recent ``DRIFT_WINDOW_SIZE``
   logged predictions against the training distribution using two
   complementary statistics:
   - **PSI** (Population Stability Index) for each numeric feature.
     PSI < 0.10 → stable, 0.10–0.25 → warning, ≥ 0.25 → critical.
   - **KS test** (Kolmogorov-Smirnov) for numeric features and
     **chi-square test** for categorical features.

3. **Prometheus gauges** — drift scores are pushed to per-feature Prometheus
   gauges so Grafana can alert on them.  The ``/drift-report`` FastAPI
   endpoint triggers a fresh compute and returns the scores as JSON plus
   an HTML report path.

4. **HTML report** — a self-contained Jinja2-rendered HTML page saved to
   ``reports/drift/<timestamp>.html``, summarising every feature's drift
   score, status, and a mini histogram.

Usage
-----
    # Standalone drift check (run after accumulating predictions)
    python -m src.drift

    # From the FastAPI endpoint:
    GET /drift-report          → JSON + HTML report saved to disk

    # Inject a prediction into the log (called internally by api/main.py):
    from src.drift import log_prediction
    log_prediction(employee_dict)
"""

from __future__ import annotations

import json
import logging
import math
import sqlite3
import textwrap
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.stats import chisquare, ks_2samp

from src.config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    DRIFT_KS_PVALUE_THRESHOLD,
    DRIFT_LOG_DB,
    DRIFT_MIN_SAMPLE_SIZE,
    DRIFT_PSI_HIGH,
    DRIFT_PSI_LOW,
    DRIFT_REPORT_DIR,
    DRIFT_WINDOW_SIZE,
    LOG_FORMAT,
    LOG_LEVEL,
    NUMERIC_FEATURES,
    TRAIN_FILE,
)

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger(__name__)

try:
    from prometheus_client import Gauge
    _DRIFT_PSI_GAUGE = Gauge(
        "attrition_drift_psi",
        "Population Stability Index per feature (higher = more drift)",
        ["feature"],
    )
    _DRIFT_KS_STAT_GAUGE = Gauge(
        "attrition_drift_ks_statistic",
        "KS test statistic per numeric feature",
        ["feature"],
    )
    _DRIFT_OVERALL_GAUGE = Gauge(
        "attrition_drift_overall_score",
        "Mean PSI across all numeric features (overall drift signal)",
    )
    _DRIFT_DRIFTED_FEATURES = Gauge(
        "attrition_drift_drifted_feature_count",
        "Number of features with PSI >= DRIFT_PSI_LOW",
    )
    PROMETHEUS_AVAILABLE = True
except ImportError:  # pragma: no cover
    PROMETHEUS_AVAILABLE = False


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class FeatureDriftResult:
    """Drift statistics for a single feature."""
    feature:    str
    test:       str             # "PSI+KS" or "PSI+chi2"
    psi:        float
    statistic:  float           # KS statistic or chi2 statistic
    p_value:    float           # KS p-value or chi2 p-value (NaN for PSI-only)
    status:     str             # "ok" | "warning" | "critical"
    n_ref:      int
    n_cur:      int


@dataclass
class DriftReport:
    """Full drift report across all features."""
    computed_at:       str
    n_reference:       int
    n_current:         int
    overall_psi:       float
    drifted_features:  int
    overall_status:    str            # "ok" | "warning" | "critical"
    features:          list[FeatureDriftResult] = field(default_factory=list)
    html_report_path:  Optional[str] = None


# ---------------------------------------------------------------------------
# SQLite prediction logger
# ---------------------------------------------------------------------------

def _get_db_connection() -> sqlite3.Connection:
    """Return a thread-safe SQLite connection (check_same_thread=False)."""
    DRIFT_LOG_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DRIFT_LOG_DB), check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")  # write-ahead log for concurrency
    return conn


def _ensure_schema(conn: sqlite3.Connection) -> None:
    """Create the predictions table if it does not already exist."""
    cols = ", ".join(f"{f} REAL" if f in NUMERIC_FEATURES else f"{f} TEXT"
                     for f in ALL_FEATURES)
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS predictions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            logged_at   TEXT    NOT NULL,
            {cols},
            prediction  INTEGER,
            leave_proba REAL,
            risk_level  TEXT
        )
    """)
    conn.commit()


def log_prediction(
    features: dict[str, Any],
    prediction: Optional[int] = None,
    leave_proba: Optional[float] = None,
    risk_level: Optional[str] = None,
) -> None:
    """Append one prediction row to the drift log database.

    Called by the FastAPI ``/predict`` handler on every successful request.
    Non-blocking: errors are logged but never re-raised so the prediction
    response is never delayed.

    Args:
        features:    Validated feature dict (output of ``predict.validate_input``).
        prediction:  Model output label (0 or 1).
        leave_proba: Predicted leave probability.
        risk_level:  "Low", "Medium", or "High".
    """
    try:
        conn = _get_db_connection()
        _ensure_schema(conn)

        all_cols = ALL_FEATURES + ["prediction", "leave_proba", "risk_level"]
        placeholders = ", ".join("?" for _ in all_cols)
        col_names    = ", ".join(all_cols)
        values = (
            [features.get(f) for f in ALL_FEATURES]
            + [prediction, leave_proba, risk_level]
        )
        conn.execute(
            f"INSERT INTO predictions (logged_at, {col_names}) "
            f"VALUES (datetime('now'), {placeholders})",
            values,
        )
        conn.commit()
        conn.close()
    except Exception as exc:
        logger.warning("Failed to log prediction to drift DB: %s", exc)


def load_logged_predictions(limit: int = DRIFT_WINDOW_SIZE) -> pd.DataFrame:
    """Load the most recent *limit* logged predictions from SQLite.

    Args:
        limit: Maximum number of rows to return.

    Returns:
        DataFrame of recent predictions, or an empty DataFrame if the table
        does not exist or has fewer rows than ``DRIFT_MIN_SAMPLE_SIZE``.
    """
    if not DRIFT_LOG_DB.exists():
        logger.info("Drift DB not found — no predictions have been logged yet")
        return pd.DataFrame()
    try:
        conn = _get_db_connection()
        _ensure_schema(conn)
        df = pd.read_sql_query(
            f"SELECT * FROM predictions ORDER BY id DESC LIMIT {limit}",
            conn,
        )
        conn.close()
        logger.info("Loaded %d logged predictions from drift DB", len(df))
        return df
    except Exception as exc:
        logger.error("Failed to read drift DB: %s", exc)
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# PSI
# ---------------------------------------------------------------------------

def _compute_psi(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Population Stability Index (PSI).

    Bins are computed on the reference distribution; the same bin edges are
    applied to the current distribution.

    Args:
        reference: Reference 1-D array (training data).
        current:   Current 1-D array (recent predictions).
        n_bins:    Number of equal-frequency bins.

    Returns:
        PSI score (0 = identical distributions, > 0.25 = significant shift).
    """
    # Use quantile-based bin edges from the reference
    quantiles = np.linspace(0, 100, n_bins + 1)
    bin_edges = np.unique(np.percentile(reference, quantiles))

    # Clip current values to reference range so no bin is empty due to range extension
    current_clipped = np.clip(current, bin_edges[0], bin_edges[-1])

    ref_counts, _ = np.histogram(reference,       bins=bin_edges)
    cur_counts, _ = np.histogram(current_clipped, bins=bin_edges)

    # Convert to proportions and guard against zero-count bins
    ref_pct = ref_counts / max(ref_counts.sum(), 1)
    cur_pct = cur_counts / max(cur_counts.sum(), 1)
    ref_pct = np.where(ref_pct < 1e-6, 1e-6, ref_pct)
    cur_pct = np.where(cur_pct < 1e-6, 1e-6, cur_pct)

    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(psi, 6)


# ---------------------------------------------------------------------------
# Status helper
# ---------------------------------------------------------------------------

def _status_from_psi(psi: float) -> str:
    if psi >= DRIFT_PSI_HIGH:
        return "critical"
    if psi >= DRIFT_PSI_LOW:
        return "warning"
    return "ok"


# ---------------------------------------------------------------------------
# Main drift computation
# ---------------------------------------------------------------------------

def compute_drift(
    reference_df: Optional[pd.DataFrame] = None,
    current_df:   Optional[pd.DataFrame] = None,
) -> Optional[DriftReport]:
    """Compute drift for all features.

    Args:
        reference_df: Training-distribution DataFrame. Defaults to
                      loading ``config.TRAIN_FILE``.
        current_df:   Recent-predictions DataFrame. Defaults to
                      loading from the drift SQLite log.

    Returns:
        :class:`DriftReport` if sufficient data is available, else ``None``.
    """
    # Load reference
    if reference_df is None:
        if not TRAIN_FILE.exists():
            logger.error("Training file not found: %s", TRAIN_FILE)
            return None
        reference_df = pd.read_csv(TRAIN_FILE)

    # Load current
    if current_df is None:
        current_df = load_logged_predictions()

    if len(current_df) < DRIFT_MIN_SAMPLE_SIZE:
        logger.warning(
            "Only %d logged predictions — need at least %d to compute drift",
            len(current_df), DRIFT_MIN_SAMPLE_SIZE,
        )
        return None

    logger.info(
        "Computing drift: reference=%d rows, current=%d rows",
        len(reference_df), len(current_df),
    )

    feature_results: list[FeatureDriftResult] = []

    # ── Numeric features: PSI + KS test ──────────────────────────────────────
    for feat in NUMERIC_FEATURES:
        if feat not in reference_df.columns or feat not in current_df.columns:
            continue
        ref_vals = reference_df[feat].dropna().to_numpy(dtype=float)
        cur_vals = current_df[feat].dropna().to_numpy(dtype=float)
        if len(ref_vals) == 0 or len(cur_vals) == 0:
            continue

        psi      = _compute_psi(ref_vals, cur_vals)
        ks_stat, ks_pval = ks_2samp(ref_vals, cur_vals)

        feature_results.append(FeatureDriftResult(
            feature=feat,
            test="PSI+KS",
            psi=round(psi, 6),
            statistic=round(float(ks_stat), 6),
            p_value=round(float(ks_pval), 6),
            status=_status_from_psi(psi),
            n_ref=len(ref_vals),
            n_cur=len(cur_vals),
        ))

    # ── Categorical features: PSI (on category proportions) + chi-square ──────
    for feat in CATEGORICAL_FEATURES:
        if feat not in reference_df.columns or feat not in current_df.columns:
            continue

        ref_counts = reference_df[feat].value_counts(normalize=True)
        cur_counts = current_df[feat].value_counts(normalize=True)

        # Align on reference categories
        all_cats = ref_counts.index.union(cur_counts.index)
        ref_pct  = ref_counts.reindex(all_cats, fill_value=1e-6)
        cur_pct  = cur_counts.reindex(all_cats, fill_value=1e-6)

        # PSI for categorical: treat proportions as the bin probabilities
        ref_p = ref_pct.to_numpy(dtype=float)
        cur_p = cur_pct.to_numpy(dtype=float)
        ref_p = np.where(ref_p < 1e-6, 1e-6, ref_p)
        cur_p = np.where(cur_p < 1e-6, 1e-6, cur_p)
        psi = float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))

        # Chi-square: compare expected (reference) vs observed (current) counts
        n_cur   = len(current_df[feat].dropna())
        obs     = (cur_p * n_cur).astype(int)
        exp     = (ref_p / ref_p.sum()) * obs.sum()
        exp     = np.where(exp < 1, 1, exp)       # avoid zero-expected cells
        chi2_stat, chi2_pval = chisquare(obs, f_exp=exp)

        feature_results.append(FeatureDriftResult(
            feature=feat,
            test="PSI+chi2",
            psi=round(float(psi), 6),
            statistic=round(float(chi2_stat), 6),
            p_value=round(float(chi2_pval), 6),
            status=_status_from_psi(float(psi)),
            n_ref=len(reference_df[feat].dropna()),
            n_cur=n_cur,
        ))

    if not feature_results:
        logger.error("No feature results computed — check column names")
        return None

    overall_psi      = round(float(np.mean([r.psi for r in feature_results])), 6)
    drifted_count    = sum(1 for r in feature_results if r.status != "ok")
    overall_status   = _status_from_psi(overall_psi)
    computed_at      = datetime.now(timezone.utc).isoformat()

    report = DriftReport(
        computed_at=computed_at,
        n_reference=len(reference_df),
        n_current=len(current_df),
        overall_psi=overall_psi,
        drifted_features=drifted_count,
        overall_status=overall_status,
        features=feature_results,
    )

    # Push to Prometheus gauges
    if PROMETHEUS_AVAILABLE:
        _push_to_prometheus(report)

    logger.info(
        "Drift computed: overall_psi=%.4f  drifted=%d/%d  status=%s",
        overall_psi, drifted_count, len(feature_results), overall_status,
    )
    return report


def _push_to_prometheus(report: DriftReport) -> None:
    """Update all Prometheus drift gauges from a completed DriftReport."""
    _DRIFT_OVERALL_GAUGE.set(report.overall_psi)
    _DRIFT_DRIFTED_FEATURES.set(report.drifted_features)
    for fr in report.features:
        _DRIFT_PSI_GAUGE.labels(feature=fr.feature).set(fr.psi)
        if fr.test == "PSI+KS":
            _DRIFT_KS_STAT_GAUGE.labels(feature=fr.feature).set(fr.statistic)


# ---------------------------------------------------------------------------
# HTML report generator
# ---------------------------------------------------------------------------

_HTML_TEMPLATE = textwrap.dedent("""\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Drift Report — {{ computed_at }}</title>
<style>
  body  { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
          margin: 0; padding: 24px; background: #f8f9fa; color: #1e1e2e; }
  h1    { color: #1e1e2e; border-bottom: 2px solid #4C9BE8; padding-bottom: 8px; }
  h2    { color: #333; margin-top: 2rem; }
  .kpi  { display: flex; gap: 16px; flex-wrap: wrap; margin: 16px 0; }
  .card { background: white; border-radius: 8px; padding: 16px 24px;
          box-shadow: 0 1px 4px rgba(0,0,0,.1); min-width: 150px; }
  .card .val { font-size: 1.8rem; font-weight: 700; }
  .card .lbl { font-size: .85rem; color: #666; }
  .ok       { color: #27AE60; }
  .warning  { color: #F5A623; }
  .critical { color: #E8694C; }
  table { width: 100%; border-collapse: collapse; background: white;
          border-radius: 8px; overflow: hidden; box-shadow: 0 1px 4px rgba(0,0,0,.1); }
  th    { background: #4C9BE8; color: white; padding: 10px 14px; text-align: left; }
  td    { padding: 9px 14px; border-bottom: 1px solid #eee; font-size: .9rem; }
  tr:last-child td { border-bottom: none; }
  tr:hover td      { background: #f0f6ff; }
  .badge { display: inline-block; padding: 2px 10px; border-radius: 12px;
           font-size: .8rem; font-weight: 600; color: white; }
  .badge-ok       { background: #27AE60; }
  .badge-warning  { background: #F5A623; }
  .badge-critical { background: #E8694C; }
  .bar-wrap { background: #eee; border-radius: 4px; height: 8px; width: 120px; display: inline-block; vertical-align: middle; }
  .bar-fill { height: 8px; border-radius: 4px; }
  footer { margin-top: 2rem; color: #999; font-size: .8rem; }
</style>
</head>
<body>
<h1>🔍 Data Drift Report</h1>
<p>Generated: <strong>{{ computed_at }}</strong></p>

<div class="kpi">
  <div class="card">
    <div class="val">{{ n_reference }}</div>
    <div class="lbl">Reference rows (train)</div>
  </div>
  <div class="card">
    <div class="val">{{ n_current }}</div>
    <div class="lbl">Current rows (recent predictions)</div>
  </div>
  <div class="card">
    <div class="val {{ overall_status }}">{{ "%.4f"|format(overall_psi) }}</div>
    <div class="lbl">Mean PSI (overall drift)</div>
  </div>
  <div class="card">
    <div class="val {{ overall_status }}">{{ drifted_features }}</div>
    <div class="lbl">Features with drift (PSI ≥ 0.10)</div>
  </div>
  <div class="card">
    <div class="val"><span class="badge badge-{{ overall_status }}">{{ overall_status.upper() }}</span></div>
    <div class="lbl">Overall status</div>
  </div>
</div>

<h2>Feature-level Drift</h2>
<table>
<thead>
  <tr>
    <th>Feature</th>
    <th>Test</th>
    <th>PSI</th>
    <th>PSI bar</th>
    <th>Test statistic</th>
    <th>p-value</th>
    <th>n ref</th>
    <th>n current</th>
    <th>Status</th>
  </tr>
</thead>
<tbody>
{% for f in features %}
  <tr>
    <td><strong>{{ f.feature }}</strong></td>
    <td>{{ f.test }}</td>
    <td>{{ "%.4f"|format(f.psi) }}</td>
    <td>
      <div class="bar-wrap">
        <div class="bar-fill" style="width:{{ [f.psi / 0.30 * 100, 100]|min }}%;
          background:{% if f.status=='critical' %}#E8694C{% elif f.status=='warning' %}#F5A623{% else %}#27AE60{% endif %}">
        </div>
      </div>
    </td>
    <td>{{ "%.4f"|format(f.statistic) }}</td>
    <td>{{ "%.4f"|format(f.p_value) if f.p_value == f.p_value else "—" }}</td>
    <td>{{ f.n_ref }}</td>
    <td>{{ f.n_cur }}</td>
    <td><span class="badge badge-{{ f.status }}">{{ f.status.upper() }}</span></td>
  </tr>
{% endfor %}
</tbody>
</table>

<h2>Thresholds</h2>
<table>
<thead><tr><th>PSI range</th><th>Status</th><th>Interpretation</th></tr></thead>
<tbody>
  <tr><td>0.00 – 0.10</td><td><span class="badge badge-ok">OK</span></td>
      <td>No significant change — distribution is stable</td></tr>
  <tr><td>0.10 – 0.25</td><td><span class="badge badge-warning">WARNING</span></td>
      <td>Minor shift — monitor closely and consider retraining</td></tr>
  <tr><td>≥ 0.25</td><td><span class="badge badge-critical">CRITICAL</span></td>
      <td>Major shift — retrain the model on updated data</td></tr>
</tbody>
</table>

<footer>Employee Attrition MLOps — drift.py &nbsp;|&nbsp; PSI thresholds per config.py</footer>
</body>
</html>
""")


def generate_html_report(report: DriftReport) -> Path:
    """Render the drift report as a self-contained HTML file.

    Args:
        report: Completed :class:`DriftReport`.

    Returns:
        :class:`pathlib.Path` to the saved HTML file.
    """
    from jinja2 import Environment

    env  = Environment(autoescape=True)
    tmpl = env.from_string(_HTML_TEMPLATE)

    # Convert dataclass to plain dict for Jinja
    ctx = asdict(report)
    ctx["features"] = [asdict(f) for f in report.features]

    html = tmpl.render(**ctx)

    DRIFT_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ts       = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = DRIFT_REPORT_DIR / f"drift_{ts}.html"
    out_path.write_text(html, encoding="utf-8")

    logger.info("Saved HTML drift report → %s", out_path)
    return out_path


# ---------------------------------------------------------------------------
# Convenience: run a full drift check and produce both JSON + HTML
# ---------------------------------------------------------------------------

def run_drift_check(save_html: bool = True) -> Optional[DriftReport]:
    """Load reference + current data, compute drift, and optionally save HTML.

    Args:
        save_html: If True, write an HTML report to ``DRIFT_REPORT_DIR``.

    Returns:
        :class:`DriftReport` or ``None`` if insufficient data.
    """
    report = compute_drift()
    if report is None:
        return None

    if save_html:
        html_path = generate_html_report(report)
        report.html_report_path = str(html_path)

    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    """Run a drift check from the command line and print the JSON summary."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Employee Attrition — Data Drift Check",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--no-html", action="store_true", default=False,
        help="Skip HTML report generation",
    )
    parser.add_argument(
        "--window", type=int, default=DRIFT_WINDOW_SIZE,
        help="Number of recent predictions to compare against reference",
    )
    args = parser.parse_args()

    logger.info("=== Drift check start ===")
    current_df = load_logged_predictions(limit=args.window)
    report = compute_drift(current_df=current_df if len(current_df) else None)

    if report is None:
        logger.warning("Not enough data to compute drift — log more predictions first.")
        return

    if not args.no_html:
        path = generate_html_report(report)
        report.html_report_path = str(path)

    summary = {
        "computed_at":      report.computed_at,
        "n_reference":      report.n_reference,
        "n_current":        report.n_current,
        "overall_psi":      report.overall_psi,
        "drifted_features": report.drifted_features,
        "overall_status":   report.overall_status,
        "html_report":      report.html_report_path,
        "features": [
            {"feature": f.feature, "psi": f.psi, "status": f.status}
            for f in report.features
        ],
    }
    print(json.dumps(summary, indent=2))
    logger.info("=== Drift check complete ===")


if __name__ == "__main__":
    main()
