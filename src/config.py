"""
Central configuration for employee-attrition-mlops.

All paths, hyper-parameters, and experiment settings live here.
Import this module wherever you need a path or parameter rather than
hard-coding values.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project root (resolved relative to this file so the project is portable)
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Data paths
# ---------------------------------------------------------------------------
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

RAW_DATA_FILE: Path = RAW_DATA_DIR / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
TRAIN_FILE: Path = PROCESSED_DATA_DIR / "train.csv"
TEST_FILE: Path = PROCESSED_DATA_DIR / "test.csv"

# ---------------------------------------------------------------------------
# Model artefact paths
# ---------------------------------------------------------------------------
MODELS_DIR: Path = PROJECT_ROOT / "models"
MODEL_FILE: Path = MODELS_DIR / "best_model.pkl"
PREPROCESSOR_FILE: Path = MODELS_DIR / "preprocessor.pkl"

# ---------------------------------------------------------------------------
# MLflow
# ---------------------------------------------------------------------------
MLFLOW_TRACKING_URI: str = "file:./mlruns"
EXPERIMENT_NAME: str = "employee-attrition"

# ---------------------------------------------------------------------------
# Target & feature settings
# ---------------------------------------------------------------------------
TARGET_COLUMN: str = "Attrition"          # Binary: "Yes" / "No"
POSITIVE_LABEL: str = "Yes"               # The class we care about

# Columns to drop before modelling (leaky, constant, or ID-like)
COLUMNS_TO_DROP: list[str] = [
    "EmployeeCount",
    "EmployeeNumber",
    "Over18",
    "StandardHours",
]

# Feature column lists (derived from the IBM HR CSV after dropping COLUMNS_TO_DROP + target)
NUMERIC_FEATURES: list[str] = [
    "Age",
    "DailyRate",
    "DistanceFromHome",
    "Education",
    "EnvironmentSatisfaction",
    "HourlyRate",
    "JobInvolvement",
    "JobLevel",
    "JobSatisfaction",
    "MonthlyIncome",
    "MonthlyRate",
    "NumCompaniesWorked",
    "PercentSalaryHike",
    "PerformanceRating",
    "RelationshipSatisfaction",
    "StockOptionLevel",
    "TotalWorkingYears",
    "TrainingTimesLastYear",
    "WorkLifeBalance",
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsSinceLastPromotion",
    "YearsWithCurrManager",
]

CATEGORICAL_FEATURES: list[str] = [
    "BusinessTravel",
    "Department",
    "EducationField",
    "Gender",
    "JobRole",
    "MaritalStatus",
    "OverTime",
]

ALL_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------
TEST_SIZE: float = 0.20
RANDOM_SEED: int = 42

# ---------------------------------------------------------------------------
# Class-imbalance strategy
#   "class_weight" — pass class_weight="balanced" to sklearn estimators
#   "smote"        — apply SMOTE oversampling before fitting (requires imblearn)
# ---------------------------------------------------------------------------
IMBALANCE_STRATEGY: str = "class_weight"   # default; override via CLI

# ---------------------------------------------------------------------------
# Model hyper-parameters
# ---------------------------------------------------------------------------
LOGISTIC_REGRESSION_PARAMS: dict = {
    "C": 1.0,
    "max_iter": 1000,
    "solver": "lbfgs",
    "random_state": RANDOM_SEED,
}

DECISION_TREE_PARAMS: dict = {
    "max_depth": 6,
    "min_samples_leaf": 20,
    "random_state": RANDOM_SEED,
}

RANDOM_FOREST_PARAMS: dict = {
    "n_estimators": 300,
    "max_depth": 8,
    "min_samples_leaf": 10,
    "n_jobs": -1,
    "random_state": RANDOM_SEED,
}

XGBOOST_PARAMS: dict = {
    "n_estimators": 400,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eval_metric": "logloss",
    "random_state": RANDOM_SEED,
}

# Registry mapping CLI name → (module_path, class_name, params_dict)
# train.py resolves these at runtime so xgboost is only imported when requested.
MODEL_REGISTRY: dict = {
    "logistic_regression": (
        "sklearn.linear_model",
        "LogisticRegression",
        LOGISTIC_REGRESSION_PARAMS,
    ),
    "decision_tree": (
        "sklearn.tree",
        "DecisionTreeClassifier",
        DECISION_TREE_PARAMS,
    ),
    "random_forest": (
        "sklearn.ensemble",
        "RandomForestClassifier",
        RANDOM_FOREST_PARAMS,
    ),
    "xgboost": (
        "xgboost",
        "XGBClassifier",
        XGBOOST_PARAMS,
    ),
}

# ---------------------------------------------------------------------------
# API settings
# ---------------------------------------------------------------------------
API_HOST: str = "0.0.0.0"
API_PORT: int = 8000
API_TITLE: str = "Employee Attrition Prediction API"
API_VERSION: str = "0.1.0"

# ---------------------------------------------------------------------------
# Prediction — risk thresholds
#   probability < RISK_LOW_THRESHOLD             → "Low"
#   RISK_LOW_THRESHOLD ≤ probability < RISK_HIGH_THRESHOLD → "Medium"
#   probability ≥ RISK_HIGH_THRESHOLD            → "High"
# ---------------------------------------------------------------------------
RISK_LOW_THRESHOLD: float  = 0.33
RISK_HIGH_THRESHOLD: float = 0.66

# Registered model name in the MLflow Model Registry
MLFLOW_REGISTERED_MODEL_NAME: str = "attrition-model"
MLFLOW_MODEL_ALIAS: str           = "production"

# ---------------------------------------------------------------------------
# Data drift monitoring
# ---------------------------------------------------------------------------
DRIFT_LOG_DB: Path = PROJECT_ROOT / "data" / "drift_log.db"
DRIFT_REPORT_DIR: Path = PROJECT_ROOT / "reports" / "drift"

# PSI thresholds: < LOW = no drift, LOW–HIGH = warning, >= HIGH = critical
DRIFT_PSI_LOW:  float = 0.10
DRIFT_PSI_HIGH: float = 0.25

# KS p-value threshold: p < threshold → drift detected
DRIFT_KS_PVALUE_THRESHOLD: float = 0.05

# Minimum number of logged predictions required before drift is computed
DRIFT_MIN_SAMPLE_SIZE: int = 50

# How many recent predictions to compare against the reference distribution
DRIFT_WINDOW_SIZE: int = 500

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL: str = "INFO"
LOG_FORMAT: str = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
