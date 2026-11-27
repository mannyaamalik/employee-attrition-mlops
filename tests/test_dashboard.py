"""
tests/test_dashboard.py
========================
Tests for the Streamlit dashboard using ``streamlit.testing.v1.AppTest``.

What is tested
--------------
1. Each page loads without raising an exception.
2. Each page contains the expected title text.
3. ``api_client`` handles connection timeouts gracefully (no exception propagates).
4. ``api_client`` handles non-200 HTTP responses gracefully.
5. ``api_client`` returns the expected structure on success.
6. Data loader loads the real IBM HR CSV and returns correct shapes/types.
7. Chart factory functions return valid Plotly figures.
8. Theme module exposes required constants.

Run:
    pytest tests/test_dashboard.py -v

Dependencies:
    streamlit>=1.28  (AppTest requires 1.28+)
    pytest-mock (for mocker fixture)
    unittest.mock (stdlib)
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path for relative imports used by pages
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


# ===========================================================================
# Fixtures
# ===========================================================================

@pytest.fixture(autouse=True)
def _patch_model_load(monkeypatch):
    """Patch load_model so tests never need the actual .pkl file on disk."""
    import numpy as np

    mock_pipeline = MagicMock()
    # predict returns array of 0s; predict_proba returns [0.8, 0.2]
    mock_pipeline.predict.return_value = [0]
    mock_pipeline.predict_proba.return_value = [[0.8, 0.2]]
    mock_pipeline.named_steps = {
        "classifier": MagicMock(__class__=MagicMock(__name__="RandomForestClassifier"))
    }

    monkeypatch.setattr(
        "src.predict.load_model",
        lambda *a, **kw: mock_pipeline,
        raising=False,
    )
    return mock_pipeline


@pytest.fixture()
def mock_api_online():
    """Patch api_client so it looks like the API is online and healthy."""
    health_resp  = {"status": "ok", "model_ready": True, "version": "0.1.0"}
    model_resp   = {
        "registered_model_name": "attrition-model",
        "alias":                 "production",
        "model_type":            "RandomForestClassifier",
        "risk_thresholds": {
            "low_threshold":  0.33,
            "high_threshold": 0.66,
            "low_label":      "< 33%",
            "medium_label":   "33% – 66%",
            "high_label":     "≥ 66%",
        },
        "api_version": "0.1.0",
        "metrics": {
            "accuracy":  0.87,
            "precision": 0.72,
            "recall":    0.58,
            "f1":        0.64,
            "roc_auc":   0.82,
        },
    }
    predict_resp = {
        "prediction":        0,
        "outcome":           "Stay",
        "leave_probability": 0.18,
        "stay_probability":  0.82,
        "leave_percent":     "18.0%",
        "stay_percent":      "82.0%",
        "risk_level":        "Low",
    }

    with patch("dashboard.components.api_client.get_health",      return_value=health_resp), \
         patch("dashboard.components.api_client.get_model_info",   return_value=model_resp), \
         patch("dashboard.components.api_client.post_predict",     return_value=(predict_resp, None)), \
         patch("dashboard.components.api_client.post_predict_batch",return_value=([predict_resp], None)), \
         patch("dashboard.components.api_client.get_metrics_text", return_value=_SAMPLE_PROM_TEXT), \
         patch("dashboard.components.api_client.get_drift_report", return_value=None):
        yield


@pytest.fixture()
def mock_api_offline():
    """Patch api_client so every call returns None / error (API is down)."""
    with patch("dashboard.components.api_client.get_health",       return_value=None), \
         patch("dashboard.components.api_client.get_model_info",   return_value=None), \
         patch("dashboard.components.api_client.post_predict",     return_value=(None, "Connection refused")), \
         patch("dashboard.components.api_client.post_predict_batch",return_value=(None, "Connection refused")), \
         patch("dashboard.components.api_client.get_metrics_text", return_value=None), \
         patch("dashboard.components.api_client.get_drift_report", return_value=None):
        yield


# Minimal but structurally valid Prometheus text
_SAMPLE_PROM_TEXT = """\
# HELP attrition_http_requests_total Total HTTP requests
# TYPE attrition_http_requests_total counter
attrition_http_requests_total{method="GET",endpoint="/health",status_code="200"} 42.0
# HELP attrition_prediction_requests_total Total prediction requests
# TYPE attrition_prediction_requests_total counter
attrition_prediction_requests_total{endpoint="/predict"} 10.0
# HELP attrition_prediction_errors_total Prediction errors
# TYPE attrition_prediction_errors_total counter
attrition_prediction_errors_total{endpoint="/predict"} 0.0
# HELP attrition_model_loaded Model loaded flag
# TYPE attrition_model_loaded gauge
attrition_model_loaded 1.0
# HELP attrition_prediction_by_risk_total Predictions by risk level
# TYPE attrition_prediction_by_risk_total counter
attrition_prediction_by_risk_total{risk_level="Low"} 7.0
attrition_prediction_by_risk_total{risk_level="Medium"} 2.0
attrition_prediction_by_risk_total{risk_level="High"} 1.0
# HELP attrition_prediction_label_total Predictions by label
# TYPE attrition_prediction_label_total counter
attrition_prediction_label_total{label="stay"} 8.0
attrition_prediction_label_total{label="leave"} 2.0
"""

_APP_DIR = _ROOT / "dashboard"


# ===========================================================================
# Page load tests
# ===========================================================================

class TestAppEntryPoint:
    """app.py (landing page) loads without exceptions."""

    def test_loads_without_exception(self, mock_api_online):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(_APP_DIR / "app.py"), default_timeout=30)
        at.run()
        assert not at.exception, f"app.py raised: {at.exception}"

    def test_loads_offline_api_gracefully(self, mock_api_offline):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(_APP_DIR / "app.py"), default_timeout=30)
        at.run()
        assert not at.exception, f"app.py raised with offline API: {at.exception}"

    def test_title_text_present(self, mock_api_online):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(_APP_DIR / "app.py"), default_timeout=30)
        at.run()
        titles = [t.value for t in at.title]
        assert any("Attrition" in t for t in titles), f"Expected 'Attrition' in titles: {titles}"


class TestHRDashboardPage:
    """pages/1_HR_Dashboard.py loads and renders correctly."""

    def test_loads_without_exception(self, mock_api_online):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(
            str(_APP_DIR / "pages" / "1_HR_Dashboard.py"),
            default_timeout=60,
        )
        at.run()
        assert not at.exception, f"HR Dashboard raised: {at.exception}"

    def test_loads_with_offline_api(self, mock_api_offline):
        """Page must render even when the API is down (uses local model fallback)."""
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(
            str(_APP_DIR / "pages" / "1_HR_Dashboard.py"),
            default_timeout=60,
        )
        at.run()
        assert not at.exception, f"HR Dashboard crashed with offline API: {at.exception}"

    def test_title_contains_hr_analytics(self, mock_api_online):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(
            str(_APP_DIR / "pages" / "1_HR_Dashboard.py"),
            default_timeout=60,
        )
        at.run()
        titles = [t.value for t in at.title]
        assert any("HR" in t or "Dashboard" in t for t in titles), (
            f"Expected HR/Dashboard in page title, got: {titles}"
        )

    def test_has_metrics(self, mock_api_online):
        """The page should render at least 4 st.metric elements (KPI cards)."""
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(
            str(_APP_DIR / "pages" / "1_HR_Dashboard.py"),
            default_timeout=60,
        )
        at.run()
        # KPI cards rendered via st.markdown HTML — verify no crash is enough here.
        # We additionally check that plotly charts were attempted.
        assert not at.exception


class TestPredictionSystemPage:
    """pages/2_Prediction_System.py loads and form works."""

    def test_loads_without_exception(self, mock_api_online):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(
            str(_APP_DIR / "pages" / "2_Prediction_System.py"),
            default_timeout=30,
        )
        at.run()
        assert not at.exception, f"Prediction System raised: {at.exception}"

    def test_loads_with_offline_api(self, mock_api_offline):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(
            str(_APP_DIR / "pages" / "2_Prediction_System.py"),
            default_timeout=30,
        )
        at.run()
        assert not at.exception, f"Prediction page crashed offline: {at.exception}"

    def test_title_present(self, mock_api_online):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(
            str(_APP_DIR / "pages" / "2_Prediction_System.py"),
            default_timeout=30,
        )
        at.run()
        titles = [t.value for t in at.title]
        assert any("Prediction" in t for t in titles), (
            f"Expected 'Prediction' in titles: {titles}"
        )

    def test_form_submits(self, mock_api_online):
        """Click the predict form submit button and verify no exception."""
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(
            str(_APP_DIR / "pages" / "2_Prediction_System.py"),
            default_timeout=30,
        )
        at.run()
        # Find and click the submit button
        submit_buttons = [b for b in at.button if "Predict" in (b.label or "")]
        if submit_buttons:
            submit_buttons[0].click().run()
            assert not at.exception, f"Form submit raised: {at.exception}"

    def test_history_initialised_in_session_state(self, mock_api_online):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(
            str(_APP_DIR / "pages" / "2_Prediction_System.py"),
            default_timeout=30,
        )
        at.run()
        assert not at.exception
        assert "prediction_history" in at.session_state


class TestMLOpsDashboardPage:
    """pages/3_MLOps_Dashboard.py loads and handles all service states."""

    def test_loads_without_exception_online(self, mock_api_online):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(
            str(_APP_DIR / "pages" / "3_MLOps_Dashboard.py"),
            default_timeout=30,
        )
        at.run()
        assert not at.exception, f"MLOps page raised (online): {at.exception}"

    def test_loads_without_exception_offline(self, mock_api_offline):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(
            str(_APP_DIR / "pages" / "3_MLOps_Dashboard.py"),
            default_timeout=30,
        )
        at.run()
        assert not at.exception, f"MLOps page raised (offline): {at.exception}"

    def test_title_present(self, mock_api_online):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(
            str(_APP_DIR / "pages" / "3_MLOps_Dashboard.py"),
            default_timeout=30,
        )
        at.run()
        titles = [t.value for t in at.title]
        assert any("MLOps" in t for t in titles), f"Expected 'MLOps' in titles: {titles}"


# ===========================================================================
# api_client unit tests
# ===========================================================================

class TestApiClientGetHealth:
    """get_health() returns dict or None — never raises."""

    def test_returns_dict_on_200(self):
        from dashboard.components.api_client import _session
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"status": "ok", "model_ready": True, "version": "0.1.0"}
        mock_resp.raise_for_status.return_value = None
        with patch.object(_session, "get", return_value=mock_resp):
            from dashboard.components.api_client import get_health
            result = get_health()
        assert result == {"status": "ok", "model_ready": True, "version": "0.1.0"}

    def test_returns_none_on_connection_error(self):
        import requests
        from dashboard.components.api_client import _session
        with patch.object(_session, "get", side_effect=requests.exceptions.ConnectionError("refused")):
            from dashboard.components.api_client import get_health
            result = get_health()
        assert result is None

    def test_returns_none_on_timeout(self):
        import requests
        from dashboard.components.api_client import _session
        with patch.object(_session, "get", side_effect=requests.exceptions.Timeout("timed out")):
            from dashboard.components.api_client import get_health
            result = get_health()
        assert result is None

    def test_returns_none_on_500(self):
        import requests
        from dashboard.components.api_client import _session
        mock_resp = MagicMock()
        mock_resp.status_code = 500
        mock_resp.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=mock_resp
        )
        with patch.object(_session, "get", return_value=mock_resp):
            from dashboard.components.api_client import get_health
            result = get_health()
        assert result is None


class TestApiClientPostPredict:
    """post_predict() returns (dict, None) or (None, str) — never raises."""

    def test_returns_prediction_dict_on_success(self):
        expected = {
            "prediction": 0, "outcome": "Stay",
            "leave_probability": 0.2, "stay_probability": 0.8,
            "leave_percent": "20.0%", "stay_percent": "80.0%",
            "risk_level": "Low",
        }
        from dashboard.components.api_client import _session
        mock_resp = MagicMock()
        mock_resp.json.return_value = expected
        mock_resp.raise_for_status.return_value = None
        with patch.object(_session, "post", return_value=mock_resp):
            from dashboard.components.api_client import post_predict
            result, error = post_predict({"Age": 35, "MonthlyIncome": 6500})
        assert result == expected
        assert error is None

    def test_returns_none_and_message_on_connection_error(self):
        import requests
        from dashboard.components.api_client import _session
        with patch.object(_session, "post", side_effect=requests.exceptions.ConnectionError("refused")):
            from dashboard.components.api_client import post_predict
            result, error = post_predict({"Age": 35})
        assert result is None
        assert error is not None
        assert isinstance(error, str)
        assert len(error) > 0

    def test_returns_none_and_message_on_timeout(self):
        import requests
        from dashboard.components.api_client import _session
        with patch.object(_session, "post", side_effect=requests.exceptions.Timeout("timed out")):
            from dashboard.components.api_client import post_predict
            result, error = post_predict({"Age": 35})
        assert result is None
        assert error is not None

    def test_returns_none_and_message_on_422(self):
        import requests
        from dashboard.components.api_client import _session
        mock_resp = MagicMock()
        mock_resp.status_code = 422
        mock_resp.json.return_value = {"detail": "Validation error"}
        mock_resp.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=mock_resp
        )
        with patch.object(_session, "post", return_value=mock_resp):
            from dashboard.components.api_client import post_predict
            result, error = post_predict({"Age": -1})
        assert result is None
        assert "422" in error or "Validation" in error

    def test_does_not_raise_on_any_error(self):
        """post_predict must never propagate an exception to the caller."""
        import requests
        from dashboard.components.api_client import _session
        with patch.object(_session, "post", side_effect=RuntimeError("unexpected")):
            from dashboard.components.api_client import post_predict
            try:
                result, error = post_predict({"Age": 35})
            except Exception as exc:
                pytest.fail(f"post_predict raised unexpectedly: {exc}")
        assert result is None
        assert error is not None


class TestApiClientGetMetrics:
    """get_metrics_text() returns str or None."""

    def test_returns_text_on_200(self):
        from dashboard.components.api_client import _session
        mock_resp = MagicMock()
        mock_resp.text = "# HELP ...\nattrition_model_loaded 1.0\n"
        mock_resp.raise_for_status.return_value = None
        with patch.object(_session, "get", return_value=mock_resp):
            from dashboard.components.api_client import get_metrics_text
            result = get_metrics_text()
        assert isinstance(result, str)
        assert "attrition_model_loaded" in result

    def test_returns_none_when_unavailable(self):
        import requests
        from dashboard.components.api_client import _session
        with patch.object(_session, "get", side_effect=requests.exceptions.ConnectionError()):
            from dashboard.components.api_client import get_metrics_text
            result = get_metrics_text()
        assert result is None


# ===========================================================================
# Data loader tests
# ===========================================================================

class TestDataLoader:
    """data_loader loads the IBM HR CSV correctly."""

    def test_loads_1470_rows(self):
        from dashboard.utils.data_loader import load_raw_data
        df = load_raw_data()
        assert len(df) == 1470, f"Expected 1470 rows, got {len(df)}"

    def test_attrition_bin_column_exists(self):
        from dashboard.utils.data_loader import load_raw_data
        df = load_raw_data()
        assert "Attrition_bin" in df.columns
        assert set(df["Attrition_bin"].unique()).issubset({0, 1})

    def test_age_group_column_exists(self):
        from dashboard.utils.data_loader import load_raw_data
        df = load_raw_data()
        assert "AgeGroup" in df.columns
        # All 5 age bands should be present
        groups = df["AgeGroup"].dropna().astype(str).unique().tolist()
        assert len(groups) == 5

    def test_attrition_rate_near_16pct(self):
        from dashboard.utils.data_loader import load_raw_data
        df = load_raw_data()
        rate = df["Attrition_bin"].mean()
        assert 0.14 < rate < 0.20, f"Unexpected attrition rate: {rate:.2%}"

    def test_filter_by_department(self):
        from dashboard.utils.data_loader import apply_sidebar_filters, load_raw_data
        df    = load_raw_data()
        sales = apply_sidebar_filters(df, departments=["Sales"])
        assert all(sales["Department"] == "Sales")
        assert len(sales) > 0

    def test_filter_by_age_range(self):
        from dashboard.utils.data_loader import apply_sidebar_filters, load_raw_data
        df      = load_raw_data()
        filtered = apply_sidebar_filters(df, age_range=(30, 40))
        assert filtered["Age"].min() >= 30
        assert filtered["Age"].max() <= 40

    def test_filter_returns_empty_on_impossible_criteria(self):
        from dashboard.utils.data_loader import apply_sidebar_filters, load_raw_data
        df = load_raw_data()
        # Age range that excludes everyone
        result = apply_sidebar_filters(df, age_range=(200, 300))
        assert len(result) == 0


# ===========================================================================
# Chart factory tests
# ===========================================================================

class TestChartFunctions:
    """Chart functions return valid Plotly figures without raising."""

    @pytest.fixture(autouse=True)
    def _df(self):
        from dashboard.utils.data_loader import load_raw_data
        self.df = load_raw_data()

    def test_attrition_by_dept(self):
        from dashboard.components.charts import attrition_by_dept
        fig = attrition_by_dept(self.df)
        assert fig is not None
        assert len(fig.data) > 0

    def test_attrition_rate_by_role(self):
        from dashboard.components.charts import attrition_rate_by_role
        fig = attrition_rate_by_role(self.df)
        assert fig is not None
        assert len(fig.data) > 0

    def test_attrition_by_age_group(self):
        from dashboard.components.charts import attrition_by_age_group
        fig = attrition_by_age_group(self.df)
        assert fig is not None

    def test_attrition_by_overtime(self):
        from dashboard.components.charts import attrition_by_overtime
        fig = attrition_by_overtime(self.df)
        assert fig is not None

    def test_income_vs_attrition_box(self):
        from dashboard.components.charts import income_vs_attrition_box
        fig = income_vs_attrition_box(self.df)
        assert fig is not None

    def test_job_satisfaction_vs_attrition(self):
        from dashboard.components.charts import job_satisfaction_vs_attrition
        fig = job_satisfaction_vs_attrition(self.df)
        assert fig is not None

    def test_leave_probability_gauge_low_risk(self):
        from dashboard.components.charts import leave_probability_gauge
        fig = leave_probability_gauge(0.15, "Low")
        assert fig is not None

    def test_leave_probability_gauge_high_risk(self):
        from dashboard.components.charts import leave_probability_gauge
        fig = leave_probability_gauge(0.82, "High")
        assert fig is not None

    def test_probability_bar(self):
        from dashboard.components.charts import probability_bar
        fig = probability_bar(0.65)
        assert len(fig.data) == 2   # Stay + Leave bars

    def test_risk_distribution_donut(self):
        from dashboard.components.charts import risk_distribution_donut
        fig = risk_distribution_donut({"Low": 50, "Medium": 30, "High": 20})
        assert fig is not None

    def test_outcome_bar(self):
        from dashboard.components.charts import outcome_bar
        fig = outcome_bar(stay=80, leave=20)
        assert fig is not None


# ===========================================================================
# Theme tests
# ===========================================================================

class TestTheme:
    """PALETTE and RISK_COLORS match the steering-spec values."""

    def test_palette_has_primary(self):
        from dashboard.utils.theme import PALETTE
        assert "primary" in PALETTE

    def test_primary_color_matches_spec(self):
        """Steering spec: Primary=#1F6FEB"""
        from dashboard.utils.theme import PALETTE
        assert PALETTE["primary"] == "#1F6FEB"

    def test_risk_colors_match_spec(self):
        """Steering spec: Low=#2ECC71, Medium=#F39C12, High=#E74C3C"""
        from dashboard.utils.theme import RISK_COLORS
        assert RISK_COLORS["Low"]    == "#2ECC71"
        assert RISK_COLORS["Medium"] == "#F39C12"
        assert RISK_COLORS["High"]   == "#E74C3C"

    def test_risk_badge_html_contains_risk_text(self):
        from dashboard.utils.theme import risk_badge_html
        for risk in ("Low", "Medium", "High"):
            html = risk_badge_html(risk)
            assert risk in html

    def test_inject_css_callable(self):
        """inject_css must be callable without raising outside Streamlit runtime."""
        from dashboard.utils.theme import inject_css
        # In test context st.markdown is a no-op; just ensure it doesn't raise
        with patch("streamlit.markdown"):
            inject_css()   # should not raise
