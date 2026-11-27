"""
train.py
========
Trains one or more classifiers on the processed training split, tracking every
run inside the MLflow experiment "employee-attrition".

Each run logs:
  • parameters   — model hyper-params + imbalance strategy
  • metrics      — accuracy, precision, recall, F1 (binary + macro), ROC-AUC
  • artifacts    — confusion-matrix PNG, ROC-curve PNG
  • model        — the fitted sklearn Pipeline via mlflow.sklearn.log_model

The model identifier also determines class-imbalance handling:
  • class_weight models  → class_weight="balanced" injected into the estimator
  • xgboost              → scale_pos_weight computed from training labels

Usage
-----
    # train all four models
    python -m src.train --model all

    # train a single model
    python -m src.train --model random_forest

    # override imbalance strategy
    python -m src.train --model all --imbalance smote
"""

from __future__ import annotations

import argparse
import importlib
import io
import logging
import tempfile
from pathlib import Path
from typing import Any, Optional

import joblib
import matplotlib
matplotlib.use("Agg")          # headless — no display server required
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from src.config import (
    EXPERIMENT_NAME,
    IMBALANCE_STRATEGY,
    LOG_FORMAT,
    LOG_LEVEL,
    MLFLOW_TRACKING_URI,
    MODEL_FILE,
    MODEL_REGISTRY,
    MODELS_DIR,
    PREPROCESSOR_FILE,
    RANDOM_SEED,
    TARGET_COLUMN,
    TRAIN_FILE,
    TEST_FILE,
)

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional imports — degrade gracefully when missing
# ---------------------------------------------------------------------------
try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
except ImportError:  # pragma: no cover
    logger.warning(
        "mlflow not installed — metrics will be printed but NOT tracked. "
        "Install with: pip install mlflow"
    )
    MLFLOW_AVAILABLE = False

VALID_MODELS = list(MODEL_REGISTRY.keys())


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load the processed train and test CSVs.

    Returns:
        Tuple ``(X_train, X_test, y_train, y_test)``.

    Raises:
        FileNotFoundError: If either processed CSV is missing (run preprocessing first).
    """
    for path in (TRAIN_FILE, TEST_FILE):
        if not path.exists():
            raise FileNotFoundError(
                f"Processed data not found: {path}\n"
                "Run preprocessing first:  python -m src.data_preprocessing"
            )

    train_df = pd.read_csv(TRAIN_FILE)
    test_df  = pd.read_csv(TEST_FILE)

    X_train = train_df.drop(columns=[TARGET_COLUMN])
    y_train = train_df[TARGET_COLUMN]
    X_test  = test_df.drop(columns=[TARGET_COLUMN])
    y_test  = test_df[TARGET_COLUMN]

    logger.info(
        "Loaded splits — train: %d rows, test: %d rows", len(X_train), len(X_test)
    )
    return X_train, X_test, y_train, y_test


def load_preprocessor() -> ColumnTransformer:
    """Load the fitted ColumnTransformer from disk.

    Returns:
        Fitted ColumnTransformer.

    Raises:
        FileNotFoundError: If the preprocessor PKL is missing.
    """
    if not PREPROCESSOR_FILE.exists():
        raise FileNotFoundError(
            f"Preprocessor not found: {PREPROCESSOR_FILE}\n"
            "Run preprocessing first:  python -m src.data_preprocessing"
        )
    preprocessor = joblib.load(PREPROCESSOR_FILE)
    logger.info("Loaded preprocessor from %s", PREPROCESSOR_FILE)
    return preprocessor


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

def _resolve_estimator(model_key: str, imbalance: str, y_train: pd.Series) -> Any:
    """Instantiate the estimator for *model_key*, injecting imbalance params.

    Args:
        model_key:  Key from ``MODEL_REGISTRY`` (e.g. ``"random_forest"``).
        imbalance:  ``"class_weight"`` or ``"smote"``.
        y_train:    Training labels (used to compute ``scale_pos_weight``).

    Returns:
        Instantiated (unfitted) estimator.

    Raises:
        ImportError: If the required library is not installed.
    """
    module_path, class_name, raw_params = MODEL_REGISTRY[model_key]
    params = dict(raw_params)   # shallow copy — don't mutate config

    # Import the estimator class dynamically
    try:
        module = importlib.import_module(module_path)
        EstimatorClass = getattr(module, class_name)
    except ImportError as exc:
        raise ImportError(
            f"Could not import {module_path}.{class_name}. "
            f"Install the required library. Original error: {exc}"
        ) from exc

    # Inject imbalance handling
    if imbalance == "class_weight":
        if model_key == "xgboost":
            # XGBoost uses scale_pos_weight = count(neg) / count(pos)
            neg = int((y_train == 0).sum())
            pos = int((y_train == 1).sum())
            params["scale_pos_weight"] = neg / max(pos, 1)
            logger.info("XGBoost scale_pos_weight = %.3f", params["scale_pos_weight"])
        elif "class_weight" in EstimatorClass().get_params():
            params["class_weight"] = "balanced"
    # "smote" strategy: SMOTE was applied during preprocessing; no extra param needed

    return EstimatorClass(**params)


def build_pipeline(
    preprocessor: ColumnTransformer,
    model_key: str,
    imbalance: str,
    y_train: pd.Series,
) -> Pipeline:
    """Wrap *preprocessor* + estimator in a sklearn Pipeline.

    Args:
        preprocessor: Fitted ColumnTransformer (cloned inside the pipeline).
        model_key:    Key from ``MODEL_REGISTRY``.
        imbalance:    Imbalance strategy string.
        y_train:      Training labels (needed for ``scale_pos_weight``).

    Returns:
        Unfitted sklearn Pipeline.
    """
    estimator = _resolve_estimator(model_key, imbalance, y_train)
    # We pass the already-fitted preprocessor but wrap it so the pipeline
    # stores it properly. Setting memory=None avoids accidental caching.
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", estimator),
        ],
        memory=None,
    )
    logger.info("Built Pipeline: preprocessor → %s", type(estimator).__name__)
    return pipeline


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def compute_metrics(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    """Predict on X_test and compute all required metrics.

    Args:
        pipeline: Fitted sklearn Pipeline.
        X_test:   Test feature matrix.
        y_test:   True binary labels.

    Returns:
        Dictionary of metric name → scalar value.
    """
    y_pred      = pipeline.predict(X_test)
    y_prob      = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy":        round(accuracy_score(y_test, y_pred), 4),
        "precision_bin":   round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall_bin":      round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1_bin":          round(f1_score(y_test, y_pred, zero_division=0), 4),
        "precision_macro": round(precision_score(y_test, y_pred, average="macro", zero_division=0), 4),
        "recall_macro":    round(recall_score(y_test, y_pred, average="macro", zero_division=0), 4),
        "f1_macro":        round(f1_score(y_test, y_pred, average="macro", zero_division=0), 4),
        "roc_auc":         round(roc_auc_score(y_test, y_prob), 4),
    }
    return metrics


def _plot_confusion_matrix(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_key: str,
) -> Path:
    """Save a confusion-matrix PNG and return the path.

    Args:
        pipeline:  Fitted Pipeline.
        X_test:    Test features.
        y_test:    True labels.
        model_key: Used in the figure title.

    Returns:
        :class:`pathlib.Path` to the saved PNG.
    """
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_estimator(
        pipeline,
        X_test,
        y_test,
        display_labels=["Stay (0)", "Leave (1)"],
        cmap="Blues",
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {model_key.replace('_', ' ').title()}")
    plt.tight_layout()

    out_path = Path(tempfile.mkdtemp()) / f"confusion_matrix_{model_key}.png"
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_roc_curve(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_key: str,
    roc_auc: float,
) -> Path:
    """Save a ROC-curve PNG and return the path.

    Args:
        pipeline:  Fitted Pipeline.
        X_test:    Test features.
        y_test:    True labels.
        model_key: Used in the figure title.
        roc_auc:   Pre-computed AUC value for the legend.

    Returns:
        :class:`pathlib.Path` to the saved PNG.
    """
    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_estimator(
        pipeline,
        X_test,
        y_test,
        name=f"{model_key.replace('_', ' ').title()} (AUC={roc_auc:.3f})",
        ax=ax,
    )
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Random")
    ax.set_title(f"ROC Curve — {model_key.replace('_', ' ').title()}")
    ax.legend(loc="lower right")
    plt.tight_layout()

    out_path = Path(tempfile.mkdtemp()) / f"roc_curve_{model_key}.png"
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Core training routine
# ---------------------------------------------------------------------------

def train_model(
    model_key: str,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    preprocessor: ColumnTransformer,
    imbalance: str = IMBALANCE_STRATEGY,
) -> tuple[dict[str, float], Optional[str]]:
    """Train a single model, evaluate it, and log everything to MLflow.

    Args:
        model_key:    Key from ``MODEL_REGISTRY``.
        X_train:      Training features (raw, pre-preprocessor).
        X_test:       Test features (raw, pre-preprocessor).
        y_train:      Training labels.
        y_test:       Test labels.
        preprocessor: Fitted ColumnTransformer (cloned inside the Pipeline).
        imbalance:    Imbalance strategy.

    Returns:
        Tuple of (metrics dict, mlflow_run_id or None).
    """
    logger.info("--- Training: %s (imbalance=%s) ---", model_key, imbalance)

    pipeline = build_pipeline(preprocessor, model_key, imbalance, y_train)
    pipeline.fit(X_train, y_train)
    logger.info("Fit complete")

    metrics = compute_metrics(pipeline, X_test, y_test)

    # Print metrics table regardless of MLflow availability
    _print_metrics(model_key, metrics)

    # Build artifact plots
    cm_path  = _plot_confusion_matrix(pipeline, X_test, y_test, model_key)
    roc_path = _plot_roc_curve(pipeline, X_test, y_test, model_key, metrics["roc_auc"])

    run_id: Optional[str] = None
    if MLFLOW_AVAILABLE:
        run_id = _log_to_mlflow(model_key, pipeline, metrics, cm_path, roc_path, imbalance)
    else:
        logger.warning("MLflow not available — skipping experiment tracking")

    # Always persist the model locally
    model_path = MODELS_DIR / f"model_{model_key}.pkl"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    logger.info("Saved pipeline → %s", model_path)

    return metrics, run_id


def _print_metrics(model_key: str, metrics: dict[str, float]) -> None:
    """Pretty-print the metrics table to the logger."""
    header = f"{'Metric':<22}  {'Value':>8}"
    sep    = "─" * 32
    rows   = "\n".join(f"  {k:<22}  {v:>8.4f}" for k, v in metrics.items())
    logger.info("\n%s\n%s\n%s\n%s", model_key.upper(), sep, rows, sep)


def _log_to_mlflow(
    model_key: str,
    pipeline: Pipeline,
    metrics: dict[str, float],
    cm_path: Path,
    roc_path: Path,
    imbalance: str,
) -> Optional[str]:
    """Log params, metrics, artifacts, and model to MLflow.

    Args:
        model_key:  Experiment run name tag.
        pipeline:   Fitted Pipeline to log.
        metrics:    Dict of metric name → value.
        cm_path:    Path to confusion-matrix PNG.
        roc_path:   Path to ROC-curve PNG.
        imbalance:  Imbalance strategy string.

    Returns:
        The MLflow run_id string, or None if logging fails.
    """
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    _, class_name, model_params = MODEL_REGISTRY[model_key]

    with mlflow.start_run(run_name=model_key) as run:
        # Parameters
        mlflow.log_param("model_name",         model_key)
        mlflow.log_param("imbalance_strategy", imbalance)
        for param_name, param_value in model_params.items():
            mlflow.log_param(param_name, param_value)

        # Metrics
        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, metric_value)

        # Artifacts
        mlflow.log_artifact(str(cm_path),  artifact_path="plots")
        mlflow.log_artifact(str(roc_path), artifact_path="plots")

        # Model
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            registered_model_name=f"attrition_{model_key}",
        )
        run_id = run.info.run_id
        logger.info("MLflow run logged for '%s'  run_id=%s", model_key, run_id)
        return run_id


# ---------------------------------------------------------------------------
# Best-model selection & registry
# ---------------------------------------------------------------------------

def select_best_model(
    all_metrics: dict[str, dict[str, float]],
) -> Optional[str]:
    """Pick the best model by F1 binary, breaking ties with ROC-AUC.

    Args:
        all_metrics: Mapping of model_key → metrics dict.

    Returns:
        The model_key of the winner, or None if the dict is empty.
    """
    if not all_metrics:
        return None
    best = max(
        all_metrics,
        key=lambda k: (all_metrics[k]["f1_bin"], all_metrics[k]["roc_auc"]),
    )
    logger.info(
        "Best model: '%s'  (F1=%.4f  ROC-AUC=%.4f)",
        best,
        all_metrics[best]["f1_bin"],
        all_metrics[best]["roc_auc"],
    )
    return best


def promote_best_model_local(best_key: str) -> None:
    """Copy the best model's pkl to ``models/best_model.pkl`` as the local 'Production' artefact.

    This is the fallback when MLflow is not available.

    Args:
        best_key: Model key of the winner.
    """
    import shutil
    src = MODELS_DIR / f"model_{best_key}.pkl"
    dst = MODEL_FILE   # config.MODEL_FILE = models/best_model.pkl
    shutil.copy2(src, dst)
    logger.info("Local promotion: %s → %s", src.name, dst.name)


def register_best_model_mlflow(
    best_key: str,
    run_id: str,
) -> None:
    """Register the best model in the MLflow Model Registry and set it to Production.

    Uses the ``aliases`` API (MLflow ≥ 2.9) with a ``"production"`` alias,
    or falls back to the deprecated ``transition_model_version_stage`` for
    older installs.

    Args:
        best_key: Model key of the winner.
        run_id:   MLflow run_id produced by that model's training run.
    """
    if not MLFLOW_AVAILABLE:
        logger.warning("MLflow not available — cannot register model")
        return

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = mlflow.tracking.MlflowClient()
    registered_name = "attrition-model"

    # Find the model version that was logged in this run
    model_uri = f"runs:/{run_id}/model"
    result = mlflow.register_model(model_uri=model_uri, name=registered_name)
    version = result.version
    logger.info(
        "Registered model '%s' version %s from run %s",
        registered_name, version, run_id,
    )

    # Tag the winning model metadata
    client.set_model_version_tag(registered_name, version, "best_by", "f1_bin")
    client.set_model_version_tag(registered_name, version, "source_model", best_key)

    # Try the modern alias API first (MLflow ≥ 2.9)
    try:
        client.set_registered_model_alias(registered_name, "production", version)
        logger.info(
            "Set alias 'production' → '%s' v%s", registered_name, version
        )
    except AttributeError:
        # Older MLflow: use stage transition
        client.transition_model_version_stage(
            name=registered_name,
            version=version,
            stage="Production",
            archive_existing_versions=True,
        )
        logger.info(
            "Transitioned '%s' v%s → Production stage", registered_name, version
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Employee Attrition — Model Training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        choices=VALID_MODELS + ["all"],
        default="all",
        help="Model to train. Use 'all' to train every model in MODEL_REGISTRY.",
    )
    parser.add_argument(
        "--imbalance",
        choices=["class_weight", "smote"],
        default=IMBALANCE_STRATEGY,
        help="Class-imbalance handling strategy.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point — load data, train requested model(s), select and register best."""
    args = _parse_args()

    logger.info("=== Training pipeline start ===")
    logger.info("model=%s  imbalance=%s", args.model, args.imbalance)

    X_train, X_test, y_train, y_test = load_splits()
    preprocessor = load_preprocessor()

    keys_to_train = VALID_MODELS if args.model == "all" else [args.model]
    all_metrics:  dict[str, dict[str, float]] = {}
    all_run_ids:  dict[str, Optional[str]]    = {}

    for key in keys_to_train:
        try:
            metrics, run_id = train_model(
                model_key=key,
                X_train=X_train,
                X_test=X_test,
                y_train=y_train,
                y_test=y_test,
                preprocessor=preprocessor,
                imbalance=args.imbalance,
            )
            all_metrics[key] = metrics
            all_run_ids[key] = run_id
        except ImportError as exc:
            logger.error("Skipping '%s' — missing dependency: %s", key, exc)

    # ── Comparison table ──────────────────────────────────────────────────────
    if all_metrics:
        header_cols = ["accuracy", "precision_bin", "recall_bin", "f1_bin", "roc_auc"]
        col_w = 15
        header = f"\n  {'Model':<24}" + "".join(f"  {c:>{col_w}}" for c in header_cols)
        sep    = "  " + "─" * (24 + (col_w + 2) * len(header_cols))
        rows   = []
        for mkey, mvals in all_metrics.items():
            row = f"  {mkey:<24}" + "".join(
                f"  {mvals.get(c, float('nan')):>{col_w}.4f}" for c in header_cols
            )
            rows.append(row)

        logger.info("\n=== Model Comparison ===%s\n%s\n%s\n%s",
                    header, sep, "\n".join(rows), sep)

    # ── Best-model selection ──────────────────────────────────────────────────
    best_key = select_best_model(all_metrics)
    if best_key:
        logger.info("Winner: %s", best_key)

        if MLFLOW_AVAILABLE and all_run_ids.get(best_key):
            register_best_model_mlflow(best_key, all_run_ids[best_key])
        else:
            # No MLflow: copy to best_model.pkl as the local production artefact
            promote_best_model_local(best_key)
            logger.info(
                "Promoted '%s' as local production model → %s", best_key, MODEL_FILE
            )

    logger.info("=== Training pipeline complete ===")


if __name__ == "__main__":
    main()
