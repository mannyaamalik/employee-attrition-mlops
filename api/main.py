"""
api/main.py
===========
FastAPI application for the employee-attrition prediction service.

Endpoints
---------
GET  /health        — liveness probe (always fast, no model dependency)
GET  /model-info    — name, version, stage/alias, and cached test metrics
POST /predict       — single employee prediction
POST /predict/batch — batch predictions (list of employees)
GET  /drift-report  — compute data-drift vs training distribution (PSI + KS)

The model is loaded exactly once at startup via the lifespan context manager
and stored in ``app.state.model``.  Every request handler reads from that
single instance — no per-request I/O.

Usage
-----
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Any, Literal, Optional

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator, model_validator
from prometheus_client import (
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST,
    REGISTRY,
)

from src.config import (
    API_TITLE,
    API_VERSION,
    LOG_FORMAT,
    LOG_LEVEL,
    MLFLOW_MODEL_ALIAS,
    MLFLOW_REGISTERED_MODEL_NAME,
    RISK_HIGH_THRESHOLD,
    RISK_LOW_THRESHOLD,
    MODEL_FILE,
)
from src.config import MODELS_DIR as _MODELS_DIR
from src.predict import PredictionResult, load_model, predict, predict_batch
from src.drift import log_prediction, run_drift_check, DriftReport

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prometheus metric definitions
# (created at import time — safe to call from multiple workers)
# ---------------------------------------------------------------------------

HTTP_REQUESTS_TOTAL = Counter(
    "attrition_http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status_code"],
)

HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "attrition_http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

PREDICTION_REQUESTS_TOTAL = Counter(
    "attrition_prediction_requests_total",
    "Total prediction requests",
    ["endpoint"],            # /predict or /predict/batch
)

PREDICTION_BY_RISK_TOTAL = Counter(
    "attrition_prediction_by_risk_total",
    "Prediction count broken down by risk level",
    ["risk_level"],          # Low | Medium | High
)

PREDICTION_LABEL_TOTAL = Counter(
    "attrition_prediction_label_total",
    "Prediction count by predicted label",
    ["label"],               # stay | leave
)

PREDICTION_ERRORS_TOTAL = Counter(
    "attrition_prediction_errors_total",
    "Prediction requests that raised a validation or server error",
    ["endpoint"],
)

MODEL_INFO_GAUGE = Gauge(
    "attrition_model_loaded",
    "1 when the production model is loaded and ready, 0 otherwise",
)


# ---------------------------------------------------------------------------
# Lifespan — model loaded once at startup
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the production model at startup; release resources on shutdown."""
    logger.info("=== API startup: loading model ===")
    try:
        app.state.model = load_model()
        app.state.model_meta = _extract_model_meta(app.state.model)
        MODEL_INFO_GAUGE.set(1)
        logger.info("Model loaded successfully: %s", app.state.model_meta.get("model_type"))
    except Exception as exc:
        logger.error("Failed to load model at startup: %s", exc)
        app.state.model      = None
        app.state.model_meta = {"error": str(exc), "status": "failed"}
        MODEL_INFO_GAUGE.set(0)
    yield
    logger.info("=== API shutdown ===")


def _extract_model_meta(pipeline) -> dict[str, Any]:
    """Extract human-readable metadata from a fitted sklearn Pipeline."""
    try:
        classifier = pipeline.named_steps["classifier"]
        return {
            "registered_model_name": MLFLOW_REGISTERED_MODEL_NAME,
            "alias":                 MLFLOW_MODEL_ALIAS,
            "model_type":            type(classifier).__name__,
            "risk_thresholds": {
                "low_threshold":    RISK_LOW_THRESHOLD,
                "high_threshold":   RISK_HIGH_THRESHOLD,
                "low_label":        "< {:.0%}".format(RISK_LOW_THRESHOLD),
                "medium_label":     "{:.0%} – {:.0%}".format(
                    RISK_LOW_THRESHOLD, RISK_HIGH_THRESHOLD
                ),
                "high_label":       "≥ {:.0%}".format(RISK_HIGH_THRESHOLD),
            },
        }
    except Exception:
        return {"registered_model_name": MLFLOW_REGISTERED_MODEL_NAME}


def _load_performance_metrics() -> dict[str, float]:
    """Load test-set metrics for the served model from ``models/metrics.json``.

    The file is written by ``src.evaluate``.  Keys are mapped to short
    dashboard-friendly names.  Returns an empty dict when unavailable.
    """
    import json
    metrics_path = _MODELS_DIR / "metrics.json"
    try:
        if not metrics_path.exists():
            return {}
        with open(metrics_path, encoding="utf-8") as fh:
            raw = json.load(fh)
        return {
            "accuracy":  raw.get("accuracy", 0.0),
            "precision": raw.get("precision_bin", 0.0),
            "recall":    raw.get("recall_bin", 0.0),
            "f1":        raw.get("f1_bin", 0.0),
            "roc_auc":   raw.get("roc_auc", 0.0),
        }
    except Exception as exc:
        logger.warning("Could not read %s: %s", metrics_path, exc)
        return {}


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    description=(
        "Predicts whether an employee will leave (Attrition = Yes/No) "
        "and classifies their risk level as Low / Medium / High."
    ),
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Prometheus middleware — records every request's method, path, status, latency
# ---------------------------------------------------------------------------

@app.middleware("http")
async def prometheus_middleware(request: Request, call_next):
    """Intercept every request to track latency, status code, and count."""
    endpoint = request.url.path
    method   = request.method
    start    = time.perf_counter()

    response = await call_next(request)

    duration = time.perf_counter() - start
    status   = str(response.status_code)

    HTTP_REQUESTS_TOTAL.labels(
        method=method, endpoint=endpoint, status_code=status
    ).inc()
    HTTP_REQUEST_DURATION_SECONDS.labels(
        method=method, endpoint=endpoint
    ).observe(duration)

    return response


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class EmployeeFeatures(BaseModel):
    """Feature input for a single employee.

    Required fields carry no default; optional fields default to dataset medians.
    All categorical values are validated against the known domain vocabulary.
    """

    # ── Required ─────────────────────────────────────────────────────────────
    Age: int = Field(..., ge=18, le=100, description="Employee age in years")
    MonthlyIncome: int = Field(
        ..., ge=1000, le=20000,
        description="Gross monthly income in USD",
    )
    OverTime: Literal["Yes", "No"] = Field(
        ..., description="Whether the employee regularly works overtime",
    )
    JobSatisfaction: int = Field(
        ..., ge=1, le=4,
        description="Job satisfaction rating 1 (Low) – 4 (Very High)",
    )
    YearsAtCompany: int = Field(
        ..., ge=0, le=40,
        description="Years with the current employer",
    )
    JobRole: Literal[
        "Healthcare Representative", "Human Resources", "Laboratory Technician",
        "Manager", "Manufacturing Director", "Research Director",
        "Research Scientist", "Sales Executive", "Sales Representative",
    ] = Field(..., description="Current job role")
    WorkLifeBalance: int = Field(
        ..., ge=1, le=4,
        description="Work-life balance rating 1 (Bad) – 4 (Best)",
    )
    JobLevel: int = Field(
        ..., ge=1, le=5,
        description="Job level / seniority 1 (Entry) – 5 (Executive)",
    )
    NumCompaniesWorked: int = Field(
        ..., ge=0, le=10,
        description="Total number of companies the employee has worked at",
    )
    DistanceFromHome: int = Field(
        ..., ge=1, le=60,
        description="Distance from home to office in km",
    )
    Gender: Literal["Female", "Male"] = Field(
        ..., description="Employee gender",
    )

    # ── Optional (defaults to typical population values) ─────────────────────
    DailyRate: int = Field(
        default=800, ge=100, le=1500, description="Daily rate USD",
    )
    Education: int = Field(
        default=3, ge=1, le=5,
        description="Education level 1 (Below College) – 5 (Doctor)",
    )
    EnvironmentSatisfaction: int = Field(
        default=3, ge=1, le=4, description="Environment satisfaction 1–4",
    )
    HourlyRate: int = Field(
        default=65, ge=30, le=100, description="Hourly rate USD",
    )
    JobInvolvement: int = Field(
        default=3, ge=1, le=4, description="Job involvement rating 1–4",
    )
    MonthlyRate: int = Field(
        default=14000, ge=2000, le=27000, description="Monthly rate (gross)",
    )
    PercentSalaryHike: int = Field(
        default=15, ge=11, le=25, description="Last salary hike percentage",
    )
    PerformanceRating: int = Field(
        default=3, ge=3, le=4, description="Performance rating 3 (Excellent) or 4 (Outstanding)",
    )
    RelationshipSatisfaction: int = Field(
        default=3, ge=1, le=4, description="Relationship satisfaction with manager 1–4",
    )
    StockOptionLevel: int = Field(
        default=1, ge=0, le=3, description="Stock option level 0–3",
    )
    TotalWorkingYears: int = Field(
        default=8, ge=0, le=40, description="Total career working years",
    )
    TrainingTimesLastYear: int = Field(
        default=3, ge=0, le=10, description="Number of training sessions last year",
    )
    YearsInCurrentRole: int = Field(
        default=3, ge=0, le=20, description="Years in current role",
    )
    YearsSinceLastPromotion: int = Field(
        default=2, ge=0, le=20, description="Years since last promotion",
    )
    YearsWithCurrManager: int = Field(
        default=3, ge=0, le=20, description="Years with current manager",
    )
    BusinessTravel: Literal["Non-Travel", "Travel_Rarely", "Travel_Frequently"] = Field(
        default="Travel_Rarely", description="Business travel frequency",
    )
    Department: Literal["Human Resources", "Research & Development", "Sales"] = Field(
        default="Research & Development", description="Department",
    )
    EducationField: Literal[
        "Human Resources", "Life Sciences", "Marketing",
        "Medical", "Other", "Technical Degree",
    ] = Field(
        default="Life Sciences", description="Field of education",
    )
    MaritalStatus: Literal["Divorced", "Married", "Single"] = Field(
        default="Single", description="Marital status",
    )

    model_config = {"json_schema_extra": {"example": {
        "Age": 35, "MonthlyIncome": 6500, "OverTime": "No",
        "JobSatisfaction": 3, "YearsAtCompany": 5, "JobRole": "Research Scientist",
        "WorkLifeBalance": 3, "JobLevel": 2, "NumCompaniesWorked": 2,
        "DistanceFromHome": 8, "Gender": "Male",
    }}}


class PredictionResponse(BaseModel):
    """Prediction output for a single employee."""

    prediction:        int   = Field(..., description="0 = Stay, 1 = Leave")
    outcome:           str   = Field(..., description='"Stay" or "Leave"')
    leave_probability: float = Field(..., description="Probability of leaving (0–1)")
    stay_probability:  float = Field(..., description="Probability of staying (0–1)")
    leave_percent:     str   = Field(..., description='Leave probability as "XX.X%"')
    stay_percent:      str   = Field(..., description='Stay probability as "XX.X%"')
    risk_level:        str   = Field(..., description='"Low", "Medium", or "High"')


class HealthResponse(BaseModel):
    status:      str = Field(..., description='"ok" or "degraded"')
    model_ready: bool
    version:     str


class ModelInfoResponse(BaseModel):
    registered_model_name: str
    alias:                 str
    model_type:            str
    risk_thresholds:       dict[str, Any]
    api_version:           str
    metrics:               dict[str, float] = Field(
        default_factory=dict,
        description="Test-set performance metrics of the loaded model",
    )


# ---------------------------------------------------------------------------
# Helper: convert PredictionResult → PredictionResponse
# ---------------------------------------------------------------------------

def _result_to_response(result: PredictionResult) -> PredictionResponse:
    return PredictionResponse(
        prediction=result.prediction,
        outcome="Leave" if result.prediction == 1 else "Stay",
        leave_probability=result.leave_proba,
        stay_probability=result.stay_proba,
        leave_percent=f"{result.leave_proba * 100:.1f}%",
        stay_percent=f"{result.stay_proba * 100:.1f}%",
        risk_level=result.risk_level,
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get(
    "/metrics",
    summary="Prometheus metrics scrape endpoint",
    tags=["ops"],
    include_in_schema=False,   # hide from OpenAPI docs — Prometheus scrapes it directly
)
def metrics() -> Response:
    """Expose Prometheus metrics in the standard text exposition format.

    Prometheus scrapes this endpoint at the interval configured in
    ``monitoring/prometheus.yml``.
    """
    return Response(
        content=generate_latest(REGISTRY),
        media_type=CONTENT_TYPE_LATEST,
    )


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Liveness probe",
    tags=["ops"],
)
def health(request: Request) -> HealthResponse:
    """Return service health.  Always responds quickly.

    ``status`` is ``"ok"`` when the model loaded successfully, ``"degraded"``
    otherwise.  Kubernetes liveness probes should use this endpoint.
    """
    model_ready = getattr(request.app.state, "model", None) is not None
    return HealthResponse(
        status="ok" if model_ready else "degraded",
        model_ready=model_ready,
        version=API_VERSION,
    )


@app.get(
    "/model-info",
    response_model=ModelInfoResponse,
    summary="Metadata about the loaded production model",
    tags=["ops"],
)
def model_info(request: Request) -> ModelInfoResponse:
    """Return metadata about the production model: name, alias, type, and
    risk-level thresholds.
    """
    if getattr(request.app.state, "model", None) is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    meta = request.app.state.model_meta
    return ModelInfoResponse(
        registered_model_name=meta.get("registered_model_name", MLFLOW_REGISTERED_MODEL_NAME),
        alias=meta.get("alias", MLFLOW_MODEL_ALIAS),
        model_type=meta.get("model_type", "unknown"),
        risk_thresholds=meta.get("risk_thresholds", {}),
        api_version=API_VERSION,
        metrics=_load_performance_metrics(),
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Predict attrition for a single employee",
    tags=["prediction"],
)
def predict_single(
    employee: EmployeeFeatures,
    request: Request,
) -> PredictionResponse:
    """Predict whether a single employee will leave.

    Supply at minimum the 11 required fields; all other fields default to
    typical population values so the caller doesn't need every column.

    Returns the prediction (0/1), outcome label, leave/stay probabilities
    as fractions and percentages, and a risk level (Low / Medium / High).
    """
    if request.app.state.model is None:
        raise HTTPException(status_code=503, detail="Model not ready")

    start = time.perf_counter()
    try:
        result = predict(
            employee.model_dump(),
            model=request.app.state.model,
        )
    except ValueError as exc:
        PREDICTION_ERRORS_TOTAL.labels(endpoint="/predict").inc()
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    elapsed_ms = (time.perf_counter() - start) * 1000
    PREDICTION_REQUESTS_TOTAL.labels(endpoint="/predict").inc()
    PREDICTION_BY_RISK_TOTAL.labels(risk_level=result.risk_level).inc()
    PREDICTION_LABEL_TOTAL.labels(label="leave" if result.prediction == 1 else "stay").inc()

    # Log to drift database (non-blocking — errors are caught inside log_prediction)
    log_prediction(
        features=employee.model_dump(),
        prediction=result.prediction,
        leave_proba=result.leave_proba,
        risk_level=result.risk_level,
    )

    logger.info(
        "predict  label=%d  risk=%s  %.1fms",
        result.prediction, result.risk_level, elapsed_ms,
    )
    return _result_to_response(result)


@app.post(
    "/predict/batch",
    response_model=list[PredictionResponse],
    summary="Predict attrition for a list of employees",
    tags=["prediction"],
)
def predict_batch_endpoint(
    employees: list[EmployeeFeatures],
    request: Request,
) -> list[PredictionResponse]:
    """Predict attrition for a batch of employees in a single call.

    Accepts a JSON array of employee objects.  Each object follows the same
    schema as ``POST /predict``.  An empty array returns an empty array.
    """
    if request.app.state.model is None:
        raise HTTPException(status_code=503, detail="Model not ready")
    if not employees:
        return []

    start = time.perf_counter()
    try:
        results = predict_batch(
            [e.model_dump() for e in employees],
            model=request.app.state.model,
        )
    except ValueError as exc:
        PREDICTION_ERRORS_TOTAL.labels(endpoint="/predict/batch").inc()
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    elapsed_ms = (time.perf_counter() - start) * 1000
    PREDICTION_REQUESTS_TOTAL.labels(endpoint="/predict/batch").inc()
    for r in results:
        PREDICTION_BY_RISK_TOTAL.labels(risk_level=r.risk_level).inc()
        PREDICTION_LABEL_TOTAL.labels(label="leave" if r.prediction == 1 else "stay").inc()

    # Log each prediction to the drift database
    for emp, r in zip(employees, results):
        log_prediction(
            features=emp.model_dump(),
            prediction=r.prediction,
            leave_proba=r.leave_proba,
            risk_level=r.risk_level,
        )

    logger.info("predict_batch  n=%d  %.1fms", len(results), elapsed_ms)
    return [_result_to_response(r) for r in results]


# ---------------------------------------------------------------------------
# Drift report endpoint
# ---------------------------------------------------------------------------

@app.get(
    "/drift-report",
    summary="Compute a data-drift report comparing recent predictions vs training data",
    tags=["ops"],
    responses={
        200: {
            "description": "Drift report (JSON summary with a link to the saved HTML file)",
            "content": {"application/json": {}},
        },
        202: {
            "description": "Not enough logged predictions yet — drift cannot be computed",
        },
    },
)
def drift_report(fmt: str = "json"):
    """Trigger a drift computation and return the summary.

    Compares the last ``DRIFT_WINDOW_SIZE`` logged predictions against the
    training distribution using PSI and KS/chi-square tests.  An HTML report
    is saved to ``reports/drift/`` on every successful run.

    Query params:
        fmt: "json" (default) returns the summary JSON.
             "html" returns the generated HTML file directly.
    """
    report: DriftReport | None = run_drift_check(save_html=True)

    if report is None:
        return JSONResponse(
            status_code=202,
            content={
                "status": "insufficient_data",
                "message": (
                    "Not enough logged predictions to compute drift. "
                    "Send more requests to /predict, then retry. "
                    "Minimum required is set in config.DRIFT_MIN_SAMPLE_SIZE."
                ),
            },
        )

    summary = {
        "computed_at":        report.computed_at,
        "n_reference":        report.n_reference,
        "n_current":         report.n_current,
        "overall_psi":       report.overall_psi,
        "drifted_features":  report.drifted_features,
        "overall_status":    report.overall_status,
        "html_report":       report.html_report_path,
        "features": [
            {
                "feature":    f.feature,
                "test":       f.test,
                "psi":        f.psi,
                "statistic":  f.statistic,
                "p_value":    f.p_value,
                "status":     f.status,
                "n_ref":      f.n_ref,
                "n_cur":      f.n_cur,
            }
            for f in report.features
        ],
    }

    if fmt == "html" and report.html_report_path:
        from pathlib import Path as _Path
        p = _Path(report.html_report_path)
        if p.exists():
            return FileResponse(p, media_type="text/html")

    return summary
