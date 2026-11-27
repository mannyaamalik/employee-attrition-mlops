"""
predict.py
==========
Standalone inference module for the employee-attrition project.

Load order
----------
1. Try the MLflow Model Registry (alias "production").
2. Fall back to ``models/best_model.pkl`` on disk.

``predict(employee_dict)`` validates the input, runs the pipeline, and returns:
  - ``prediction``  : 0 (stay) or 1 (leave)
  - ``leave_proba`` : probability of leaving  (0.0 – 1.0)
  - ``stay_proba``  : probability of staying  (0.0 – 1.0)
  - ``risk_level``  : "Low" | "Medium" | "High"

Thresholds are defined in config.py so they can be adjusted without touching
this file.

Usage
-----
    # batch inference on a CSV
    python -m src.predict --input data/processed/test.csv --output predictions.csv

    # single employee via JSON
    python -m src.predict --json '{"Age": 28, "OverTime": "Yes", ...}'
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Literal, Optional

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    LOG_FORMAT,
    LOG_LEVEL,
    MLFLOW_MODEL_ALIAS,
    MLFLOW_REGISTERED_MODEL_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_FILE,
    NUMERIC_FEATURES,
    RISK_HIGH_THRESHOLD,
    RISK_LOW_THRESHOLD,
    TARGET_COLUMN,
)

# Re-export ALL_FEATURES from config for callers that import it from here
__all__ = [
    "load_model",
    "predict",
    "predict_batch",
    "classify_risk",
    "validate_input",
    "PredictionResult",
]

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger(__name__)

try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:  # pragma: no cover
    MLFLOW_AVAILABLE = False


# ---------------------------------------------------------------------------
# Domain knowledge: valid values and ranges for every field
# ---------------------------------------------------------------------------

FIELD_RULES: dict[str, dict[str, Any]] = {
    # Numeric fields: (min, max) inclusive
    "Age":                       {"type": "int",   "min": 18,    "max": 100},
    "DailyRate":                 {"type": "int",   "min": 100,   "max": 1500},
    "DistanceFromHome":          {"type": "int",   "min": 1,     "max": 60},
    "Education":                 {"type": "int",   "min": 1,     "max": 5},
    "EnvironmentSatisfaction":   {"type": "int",   "min": 1,     "max": 4},
    "HourlyRate":                {"type": "int",   "min": 30,    "max": 100},
    "JobInvolvement":            {"type": "int",   "min": 1,     "max": 4},
    "JobLevel":                  {"type": "int",   "min": 1,     "max": 5},
    "JobSatisfaction":           {"type": "int",   "min": 1,     "max": 4},
    "MonthlyIncome":             {"type": "int",   "min": 1000,  "max": 20000},
    "MonthlyRate":               {"type": "int",   "min": 2000,  "max": 27000},
    "NumCompaniesWorked":        {"type": "int",   "min": 0,     "max": 10},
    "PercentSalaryHike":         {"type": "int",   "min": 11,    "max": 25},
    "PerformanceRating":         {"type": "int",   "min": 3,     "max": 4},
    "RelationshipSatisfaction":  {"type": "int",   "min": 1,     "max": 4},
    "StockOptionLevel":          {"type": "int",   "min": 0,     "max": 3},
    "TotalWorkingYears":         {"type": "int",   "min": 0,     "max": 40},
    "TrainingTimesLastYear":     {"type": "int",   "min": 0,     "max": 10},
    "WorkLifeBalance":           {"type": "int",   "min": 1,     "max": 4},
    "YearsAtCompany":            {"type": "int",   "min": 0,     "max": 40},
    "YearsInCurrentRole":        {"type": "int",   "min": 0,     "max": 20},
    "YearsSinceLastPromotion":   {"type": "int",   "min": 0,     "max": 20},
    "YearsWithCurrManager":      {"type": "int",   "min": 0,     "max": 20},
    # Categorical fields: allowed values
    "BusinessTravel": {
        "type": "str",
        "values": {"Non-Travel", "Travel_Rarely", "Travel_Frequently"},
    },
    "Department": {
        "type": "str",
        "values": {"Human Resources", "Research & Development", "Sales"},
    },
    "EducationField": {
        "type": "str",
        "values": {
            "Human Resources", "Life Sciences", "Marketing",
            "Medical", "Other", "Technical Degree",
        },
    },
    "Gender":       {"type": "str", "values": {"Female", "Male"}},
    "JobRole": {
        "type": "str",
        "values": {
            "Healthcare Representative", "Human Resources",
            "Laboratory Technician", "Manager", "Manufacturing Director",
            "Research Director", "Research Scientist",
            "Sales Executive", "Sales Representative",
        },
    },
    "MaritalStatus": {"type": "str", "values": {"Divorced", "Married", "Single"}},
    "OverTime":      {"type": "str", "values": {"No", "Yes"}},
}

# Default values used to fill missing optional fields
_DEFAULTS: dict[str, Any] = {
    "DailyRate":                800,
    "Education":                3,
    "EnvironmentSatisfaction":  3,
    "HourlyRate":               65,
    "JobInvolvement":           3,
    "MonthlyRate":              14000,
    "PercentSalaryHike":        15,
    "PerformanceRating":        3,
    "RelationshipSatisfaction": 3,
    "StockOptionLevel":         1,
    "TotalWorkingYears":        8,
    "TrainingTimesLastYear":    3,
    "YearsInCurrentRole":       3,
    "YearsSinceLastPromotion":  2,
    "YearsWithCurrManager":     3,
    "BusinessTravel":           "Travel_Rarely",
    "Department":               "Research & Development",
    "EducationField":           "Life Sciences",
    "Gender":                   "Male",
    "MaritalStatus":            "Single",
}


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

class PredictionResult:
    """Container for a single prediction result."""

    def __init__(
        self,
        prediction: int,
        leave_proba: float,
        stay_proba: float,
        risk_level: str,
    ) -> None:
        self.prediction  = prediction    # 0 = stay, 1 = leave
        self.leave_proba = round(leave_proba, 4)
        self.stay_proba  = round(stay_proba, 4)
        self.risk_level  = risk_level

    def to_dict(self) -> dict[str, Any]:
        """Serialisable representation."""
        return {
            "prediction":          self.prediction,
            "leave_probability":   self.leave_proba,
            "stay_probability":    self.stay_proba,
            "risk_level":          self.risk_level,
            "outcome":             "Leave" if self.prediction == 1 else "Stay",
        }

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"PredictionResult(prediction={self.prediction}, "
            f"leave_proba={self.leave_proba:.3f}, risk={self.risk_level})"
        )


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(force_local: bool = False) -> Pipeline:
    """Load the production model.

    Load order:
    1. MLflow Model Registry alias ``"production"`` (if MLflow available and
       ``force_local=False``).
    2. ``models/best_model.pkl`` on disk.

    Args:
        force_local: Skip MLflow and load from disk directly.

    Returns:
        Fitted sklearn Pipeline.

    Raises:
        FileNotFoundError: If neither source is available.
    """
    if MLFLOW_AVAILABLE and not force_local:
        try:
            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
            model_uri = (
                f"models:/{MLFLOW_REGISTERED_MODEL_NAME}@{MLFLOW_MODEL_ALIAS}"
            )
            pipeline = mlflow.sklearn.load_model(model_uri)
            logger.info(
                "Loaded model from MLflow registry: %s@%s",
                MLFLOW_REGISTERED_MODEL_NAME, MLFLOW_MODEL_ALIAS,
            )
            return pipeline
        except Exception as exc:
            logger.warning(
                "Could not load from MLflow registry (%s) — falling back to disk", exc
            )

    # Disk fallback
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"No model found at {MODEL_FILE}.\n"
            "Run:  python -m src.train --model all"
        )
    pipeline = joblib.load(MODEL_FILE)
    logger.info("Loaded model from disk: %s", MODEL_FILE)
    return pipeline


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def validate_input(employee: dict[str, Any]) -> dict[str, Any]:
    """Validate and coerce one employee feature dict.

    Checks:
    - Required fields (ones without defaults) are present.
    - Numeric fields are within their valid range.
    - Categorical fields contain a known value.
    - Fills in optional fields from ``_DEFAULTS`` if absent.

    Args:
        employee: Raw dict of feature name → value.

    Returns:
        Validated (and default-filled) dict ready for DataFrame construction.

    Raises:
        ValueError: With a descriptive message for the first invalid/missing field.
    """
    # Required fields: ALL_FEATURES minus those in _DEFAULTS
    required = set(ALL_FEATURES) - set(_DEFAULTS.keys())
    filled   = {**_DEFAULTS, **employee}   # defaults first, then caller values

    # Check required fields
    missing = required - set(filled.keys())
    if missing:
        raise ValueError(
            f"Missing required field(s): {sorted(missing)}. "
            f"Required fields are: {sorted(required)}"
        )

    # Validate each known field
    errors: list[str] = []
    for field, rules in FIELD_RULES.items():
        if field not in filled:
            continue
        val = filled[field]
        if rules["type"] == "int":
            try:
                val = int(val)
            except (TypeError, ValueError):
                errors.append(f"'{field}' must be an integer, got {val!r}")
                continue
            if not (rules["min"] <= val <= rules["max"]):
                errors.append(
                    f"'{field}' = {val} is outside valid range "
                    f"[{rules['min']}, {rules['max']}]"
                )
            filled[field] = val
        elif rules["type"] == "str":
            val = str(val).strip()
            if val not in rules["values"]:
                errors.append(
                    f"'{field}' = {val!r} is not a valid value. "
                    f"Allowed: {sorted(rules['values'])}"
                )
            filled[field] = val

    if errors:
        raise ValueError("Input validation failed:\n  • " + "\n  • ".join(errors))

    return filled


# ---------------------------------------------------------------------------
# Risk classification
# ---------------------------------------------------------------------------

def classify_risk(leave_proba: float) -> str:
    """Map a leave probability to a risk label.

    Thresholds are sourced from ``config.RISK_LOW_THRESHOLD`` and
    ``config.RISK_HIGH_THRESHOLD``.

    Args:
        leave_proba: Probability of the employee leaving (0.0 – 1.0).

    Returns:
        ``"Low"``, ``"Medium"``, or ``"High"``.
    """
    if leave_proba < RISK_LOW_THRESHOLD:
        return "Low"
    if leave_proba < RISK_HIGH_THRESHOLD:
        return "Medium"
    return "High"


# ---------------------------------------------------------------------------
# Prediction API
# ---------------------------------------------------------------------------

def predict(
    employee: dict[str, Any],
    model: Optional[Pipeline] = None,
) -> PredictionResult:
    """Predict attrition for a single employee.

    Args:
        employee: Dict of feature name → value. Required fields:
                  Age, MonthlyIncome, OverTime, JobSatisfaction,
                  YearsAtCompany, JobRole, WorkLifeBalance, JobLevel,
                  NumCompaniesWorked, DistanceFromHome.
                  All other fields fall back to sensible defaults.
        model:    Pre-loaded Pipeline. Loaded from registry/disk if None.

    Returns:
        :class:`PredictionResult` with prediction, probabilities, and risk level.

    Raises:
        ValueError: If input validation fails.
    """
    if model is None:
        model = load_model()

    validated   = validate_input(employee)
    row         = {col: validated[col] for col in ALL_FEATURES}
    df          = pd.DataFrame([row])

    leave_proba = float(model.predict_proba(df)[0, 1])
    stay_proba  = 1.0 - leave_proba
    prediction  = int(model.predict(df)[0])
    risk_level  = classify_risk(leave_proba)

    logger.debug(
        "predict: label=%d  leave_proba=%.4f  risk=%s",
        prediction, leave_proba, risk_level,
    )
    return PredictionResult(prediction, leave_proba, stay_proba, risk_level)


def predict_batch(
    employees: list[dict[str, Any]],
    model: Optional[Pipeline] = None,
) -> list[PredictionResult]:
    """Predict attrition for a list of employees.

    Each dict follows the same schema as :func:`predict`.

    Args:
        employees: List of employee feature dicts.
        model:     Pre-loaded Pipeline. Loaded from registry/disk if None.

    Returns:
        List of :class:`PredictionResult`, one per input row.

    Raises:
        ValueError: If any employee dict fails validation.
    """
    if not employees:
        return []
    if model is None:
        model = load_model()

    rows: list[dict[str, Any]] = []
    for i, emp in enumerate(employees):
        try:
            validated = validate_input(emp)
        except ValueError as exc:
            raise ValueError(f"Row {i}: {exc}") from exc
        rows.append({col: validated[col] for col in ALL_FEATURES})

    df           = pd.DataFrame(rows)
    leave_probas = model.predict_proba(df)[:, 1]
    predictions  = model.predict(df)

    return [
        PredictionResult(
            prediction=int(pred),
            leave_proba=float(lp),
            stay_proba=float(1.0 - lp),
            risk_level=classify_risk(float(lp)),
        )
        for pred, lp in zip(predictions, leave_probas)
    ]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Employee Attrition — Batch / Single Prediction",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--input",
        type=Path,
        help="Path to a CSV file for batch prediction.",
    )
    group.add_argument(
        "--json",
        type=str,
        dest="json_str",
        help="Single employee as a JSON string.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path for the output CSV (batch mode only).",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        default=False,
        help="Force loading the local model, skipping MLflow.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = _parse_args()

    logger.info("=== Prediction pipeline start ===")
    model = load_model(force_local=args.local)

    if args.json_str:
        employee = json.loads(args.json_str)
        result   = predict(employee, model=model)
        print(json.dumps(result.to_dict(), indent=2))
    else:
        if not args.input.exists():
            raise FileNotFoundError(f"Input file not found: {args.input}")

        df = pd.read_csv(args.input)
        if TARGET_COLUMN in df.columns:
            df = df.drop(columns=[TARGET_COLUMN])

        records = df.to_dict(orient="records")
        results = predict_batch(records, model=model)

        out_df = df.copy()
        out_df["prediction"]        = [r.prediction  for r in results]
        out_df["leave_probability"] = [r.leave_proba  for r in results]
        out_df["stay_probability"]  = [r.stay_proba   for r in results]
        out_df["risk_level"]        = [r.risk_level   for r in results]

        out_path = args.output or args.input.with_stem(args.input.stem + "_predictions")
        out_df.to_csv(out_path, index=False)
        logger.info("Saved %d predictions → %s", len(results), out_path)

    logger.info("=== Prediction pipeline complete ===")


if __name__ == "__main__":
    main()
