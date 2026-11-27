"""
dashboard/components/api_client.py
====================================
Thin HTTP client for the FastAPI prediction service.

All communication with the backend goes through this module.
Every function:
  - Uses a ``requests.Session`` with retry logic (3 retries, exponential backoff).
  - Applies a sensible timeout so the UI never hangs indefinitely.
  - Returns ``None`` (not raises) on network or HTTP errors, letting callers
    decide how to surface the failure in the UI.
  - Logs errors at WARNING level for server-side visibility.

Configuration
-------------
``API_BASE_URL`` is read from the ``API_URL`` environment variable (spec
requirement) with a fallback to ``http://localhost:8000``.

Usage
-----
    from dashboard.components.api_client import get_health, post_predict
    health = get_health()          # dict or None
    result = post_predict(payload) # dict or None
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Base URL — read from environment (spec: API_URL env var)
# ---------------------------------------------------------------------------

API_BASE_URL: str = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
MLFLOW_UI_URL: str = os.environ.get("MLFLOW_UI_URL", "http://localhost:5000")
GRAFANA_URL: str   = os.environ.get("GRAFANA_URL",   "http://localhost:3000")
API_DOCS_URL: str  = f"{API_BASE_URL}/docs"

# ---------------------------------------------------------------------------
# Shared session with retry + backoff
# ---------------------------------------------------------------------------

_DEFAULT_TIMEOUT: int = 8   # seconds

def _make_session() -> requests.Session:
    """Create a requests.Session with retry/backoff pre-configured.

    Retries on connection errors and 5xx responses (but not on 4xx,
    which indicate caller mistakes and should surface immediately).

    Returns:
        Configured :class:`requests.Session`.
    """
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=0.4,          # waits: 0, 0.4, 0.8 seconds
        status_forcelist=[500, 502, 503, 504],
        allowed_methods=["GET", "POST"],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


# Module-level session (re-used across calls in the same process)
_session: requests.Session = _make_session()


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _get(path: str, timeout: int = _DEFAULT_TIMEOUT) -> Optional[dict[str, Any]]:
    """Perform a GET request and return the parsed JSON body.

    Args:
        path:    URL path (appended to ``API_BASE_URL``).
        timeout: Request timeout in seconds.

    Returns:
        Parsed JSON dict, or ``None`` on any error.
    """
    url = f"{API_BASE_URL}{path}"
    try:
        resp = _session.get(url, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        logger.warning("API connection refused: %s", url)
    except requests.exceptions.Timeout:
        logger.warning("API request timed out: %s", url)
    except requests.exceptions.HTTPError as exc:
        logger.warning("API HTTP error %s: %s", exc.response.status_code, url)
    except Exception as exc:
        logger.warning("API GET %s unexpected error: %s", url, exc)
    return None


def _post(
    path: str,
    payload: dict[str, Any],
    timeout: int = _DEFAULT_TIMEOUT,
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Perform a POST request with a JSON body.

    Args:
        path:    URL path (appended to ``API_BASE_URL``).
        payload: JSON-serialisable request body.
        timeout: Request timeout in seconds.

    Returns:
        A ``(result_dict, error_message)`` tuple.
        On success: ``(dict, None)``.
        On failure: ``(None, human-readable error string)``.
    """
    url = f"{API_BASE_URL}{path}"
    try:
        resp = _session.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json(), None
    except requests.exceptions.ConnectionError:
        msg = f"Could not connect to API at **{API_BASE_URL}**. Is the service running?"
        logger.warning("API connection refused: %s", url)
        return None, msg
    except requests.exceptions.Timeout:
        msg = f"Request to {url} timed out after {timeout} s."
        logger.warning("API timeout: %s", url)
        return None, msg
    except requests.exceptions.HTTPError as exc:
        try:
            detail = exc.response.json().get("detail", str(exc))
        except Exception:
            detail = str(exc)
        msg = f"API error {exc.response.status_code}: {detail}"
        logger.warning("API POST %s → %s: %s", url, exc.response.status_code, detail)
        return None, msg
    except Exception as exc:
        msg = f"Unexpected error calling {url}: {exc}"
        logger.warning(msg)
        return None, msg


# ---------------------------------------------------------------------------
# Public API surface
# ---------------------------------------------------------------------------

def get_health() -> Optional[dict[str, Any]]:
    """Call ``GET /health`` and return the parsed response.

    Returns:
        Health dict e.g. ``{"status": "ok", "model_ready": True, "version": "0.1.0"}``,
        or ``None`` if the API is unreachable.
    """
    return _get("/health", timeout=4)


def get_model_info() -> Optional[dict[str, Any]]:
    """Call ``GET /model-info`` and return the parsed response.

    Returns:
        Model metadata dict or ``None`` on failure.
    """
    return _get("/model-info")


def post_predict(
    payload: dict[str, Any],
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Call ``POST /predict`` with a single-employee payload.

    Args:
        payload: Employee feature dict (see ``EmployeeFeatures`` Pydantic model).

    Returns:
        ``(prediction_dict, error_message)`` tuple.
    """
    return _post("/predict", payload)


def post_predict_batch(
    employees: list[dict[str, Any]],
) -> tuple[Optional[list[dict[str, Any]]], Optional[str]]:
    """Call ``POST /predict/batch`` with a list of employees.

    Args:
        employees: List of employee feature dicts.

    Returns:
        ``(list_of_predictions, error_message)`` tuple.
    """
    result, err = _post("/predict/batch", employees, timeout=30)
    if isinstance(result, list):
        return result, None
    return None, err


def get_drift_report() -> Optional[dict[str, Any]]:
    """Call ``GET /drift-report`` and return the parsed JSON summary.

    Returns:
        Drift report dict or ``None`` on failure / insufficient data.
    """
    return _get("/drift-report", timeout=20)


def get_metrics_text() -> Optional[str]:
    """Fetch the raw Prometheus ``/metrics`` text.

    Returns:
        Plain-text Prometheus exposition format, or ``None`` on failure.
    """
    url = f"{API_BASE_URL}/metrics"
    try:
        resp = _session.get(url, timeout=6)
        resp.raise_for_status()
        return resp.text
    except Exception as exc:
        logger.warning("Failed to fetch /metrics: %s", exc)
        return None
