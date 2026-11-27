"""
evaluate.py
===========
Standalone evaluation module for the employee-attrition project.

Responsibilities
----------------
1. Load any trained pipeline + the held-out test split.
2. Compute a full set of class-imbalance-aware metrics.
3. Produce and save three publication-quality plots:
     - Confusion matrix
     - ROC curve
     - Precision-recall curve
4. Optionally log everything back to an MLflow run.
5. Print a formatted summary table.

Usage
-----
    # Evaluate the best local model (models/best_model.pkl)
    python -m src.evaluate

    # Evaluate a specific saved pipeline
    python -m src.evaluate --model-path models/model_random_forest.pkl

    # Save plots to a custom directory
    python -m src.evaluate --output-dir reports/figures
"""

from __future__ import annotations

import argparse
import logging
import tempfile
from pathlib import Path
from typing import Optional

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from src.config import (
    EXPERIMENT_NAME,
    LOG_FORMAT,
    LOG_LEVEL,
    MODELS_DIR,
    MODEL_FILE,
    MLFLOW_TRACKING_URI,
    TARGET_COLUMN,
    TEST_FILE,
)

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger(__name__)

try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:  # pragma: no cover
    MLFLOW_AVAILABLE = False


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_model(model_path: Optional[Path] = None) -> Pipeline:
    """Load a serialised sklearn Pipeline from disk.

    Args:
        model_path: Path to a ``.pkl`` file. Defaults to ``config.MODEL_FILE``.

    Returns:
        Fitted sklearn Pipeline.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    path = Path(model_path) if model_path is not None else MODEL_FILE
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    pipeline = joblib.load(path)
    logger.info("Loaded model from %s  (%s)", path, type(pipeline).__name__)
    return pipeline


def load_test_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load the held-out test split.

    Returns:
        Tuple ``(X_test, y_test)``.

    Raises:
        FileNotFoundError: If the processed test CSV is missing.
    """
    if not TEST_FILE.exists():
        raise FileNotFoundError(
            f"Test file not found: {TEST_FILE}\n"
            "Run:  python -m src.data_preprocessing"
        )
    df = pd.read_csv(TEST_FILE)
    X_test = df.drop(columns=[TARGET_COLUMN])
    y_test = df[TARGET_COLUMN]
    logger.info("Loaded test data: %d rows, %d features", len(X_test), X_test.shape[1])
    return X_test, y_test


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    """Compute the full suite of class-imbalance-aware evaluation metrics.

    Metrics returned
    ----------------
    accuracy, precision_bin, recall_bin, f1_bin,
    precision_macro, recall_macro, f1_macro,
    roc_auc, avg_precision (area under PR curve),
    true_negatives, false_positives, false_negatives, true_positives

    Args:
        pipeline: Fitted sklearn Pipeline with a ``predict_proba`` method.
        X_test:   Test feature matrix.
        y_test:   True binary labels.

    Returns:
        Ordered dict of metric name → scalar value.
    """
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    metrics: dict[str, float] = {
        "accuracy":        round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_bin":   round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall_bin":      round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_bin":          round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "precision_macro": round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro":    round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro":        round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "roc_auc":         round(float(roc_auc_score(y_test, y_prob)), 4),
        "avg_precision":   round(float(average_precision_score(y_test, y_prob)), 4),
        "true_negatives":  float(tn),
        "false_positives": float(fp),
        "false_negatives": float(fn),
        "true_positives":  float(tp),
    }
    return metrics


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    title: str = "Confusion Matrix",
    output_dir: Optional[Path] = None,
) -> Path:
    """Plot and save the confusion matrix.

    Args:
        pipeline:   Fitted Pipeline.
        X_test:     Test features.
        y_test:     True labels.
        title:      Figure title.
        output_dir: Directory for the PNG. Defaults to a temp dir.

    Returns:
        Path to the saved PNG.
    """
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay.from_estimator(
        pipeline,
        X_test,
        y_test,
        display_labels=["Stay (0)", "Leave (1)"],
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )
    # Annotate with rates
    cm = disp.confusion_matrix
    n = cm.sum()
    for (i, j), v in np.ndenumerate(cm):
        ax.text(
            j, i + 0.3,
            f"({v/n*100:.1f}%)",
            ha="center", va="center", fontsize=8, color="grey",
        )

    ax.set_title(title, fontweight="bold", pad=10)
    plt.tight_layout()

    out_dir = Path(output_dir) if output_dir else Path(tempfile.mkdtemp())
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "confusion_matrix.png"
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved confusion matrix → %s", out_path)
    return out_path


def plot_roc_curve(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    roc_auc: Optional[float] = None,
    title: str = "ROC Curve",
    output_dir: Optional[Path] = None,
) -> Path:
    """Plot and save the ROC curve.

    Args:
        pipeline:   Fitted Pipeline.
        X_test:     Test features.
        y_test:     True labels.
        roc_auc:    Pre-computed AUC (computed internally if None).
        title:      Figure title.
        output_dir: Directory for the PNG.

    Returns:
        Path to the saved PNG.
    """
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_val = roc_auc if roc_auc is not None else roc_auc_score(y_test, y_prob)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, lw=2, color="#E8694C",
            label=f"Classifier (AUC = {auc_val:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC = 0.500)")
    ax.fill_between(fpr, tpr, alpha=0.07, color="#E8694C")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    out_dir = Path(output_dir) if output_dir else Path(tempfile.mkdtemp())
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "roc_curve.png"
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved ROC curve → %s", out_path)
    return out_path


def plot_precision_recall_curve(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    avg_precision: Optional[float] = None,
    title: str = "Precision-Recall Curve",
    output_dir: Optional[Path] = None,
) -> Path:
    """Plot and save the precision-recall curve.

    Args:
        pipeline:      Fitted Pipeline.
        X_test:        Test features.
        y_test:        True labels.
        avg_precision: Pre-computed AP score (computed internally if None).
        title:         Figure title.
        output_dir:    Directory for the PNG.

    Returns:
        Path to the saved PNG.
    """
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_prob)
    ap = avg_precision if avg_precision is not None else average_precision_score(y_test, y_prob)
    baseline = float(y_test.mean())

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(recall_vals, precision_vals, lw=2, color="#4C9BE8",
            label=f"Classifier (AP = {ap:.3f})")
    ax.axhline(baseline, color="k", linestyle="--", lw=1,
               label=f"Baseline (AP = {baseline:.3f})")
    ax.fill_between(recall_vals, precision_vals, alpha=0.07, color="#4C9BE8")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    plt.tight_layout()

    out_dir = Path(output_dir) if output_dir else Path(tempfile.mkdtemp())
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "precision_recall_curve.png"
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved PR curve → %s", out_path)
    return out_path


def generate_all_plots(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    metrics: dict[str, float],
    output_dir: Optional[Path] = None,
    model_name: str = "model",
) -> dict[str, Path]:
    """Generate all three evaluation plots and return their paths.

    Args:
        pipeline:    Fitted Pipeline.
        X_test:      Test features.
        y_test:      True labels.
        metrics:     Pre-computed metrics dict (used for titles + legend labels).
        output_dir:  Directory for PNGs. Defaults to a temp dir.
        model_name:  Inserted into figure titles.

    Returns:
        Dict mapping plot name → Path.
    """
    label = model_name.replace("_", " ").title()
    return {
        "confusion_matrix": plot_confusion_matrix(
            pipeline, X_test, y_test,
            title=f"Confusion Matrix — {label}",
            output_dir=output_dir,
        ),
        "roc_curve": plot_roc_curve(
            pipeline, X_test, y_test,
            roc_auc=metrics.get("roc_auc"),
            title=f"ROC Curve — {label}",
            output_dir=output_dir,
        ),
        "precision_recall": plot_precision_recall_curve(
            pipeline, X_test, y_test,
            avg_precision=metrics.get("avg_precision"),
            title=f"Precision-Recall Curve — {label}",
            output_dir=output_dir,
        ),
    }


# ---------------------------------------------------------------------------
# MLflow logging
# ---------------------------------------------------------------------------

def log_metrics_to_mlflow(
    metrics: dict[str, float],
    plot_paths: Optional[dict[str, Path]] = None,
    run_id: Optional[str] = None,
) -> None:
    """Log metrics and plot artifacts to an existing or new MLflow run.

    Args:
        metrics:    Metrics dict from :func:`compute_metrics`.
        plot_paths: Optional dict of plot name → Path from :func:`generate_all_plots`.
        run_id:     Existing run ID to append to. Creates a new run if None.
    """
    if not MLFLOW_AVAILABLE:
        logger.warning("MLflow not installed — skipping metric logging")
        return

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    ctx = mlflow.start_run(run_id=run_id) if run_id else mlflow.start_run(run_name="evaluation")
    with ctx:
        scalar_keys = {
            "accuracy", "precision_bin", "recall_bin", "f1_bin",
            "precision_macro", "recall_macro", "f1_macro",
            "roc_auc", "avg_precision",
        }
        for k, v in metrics.items():
            if k in scalar_keys:
                mlflow.log_metric(k, v)

        if plot_paths:
            for _, path in plot_paths.items():
                mlflow.log_artifact(str(path), artifact_path="evaluation_plots")

    logger.info("Metrics and plots logged to MLflow run")


# ---------------------------------------------------------------------------
# Summary printer
# ---------------------------------------------------------------------------

def print_summary(metrics: dict[str, float], model_name: str = "model") -> None:
    """Print a formatted evaluation summary to the logger.

    Args:
        metrics:    Output of :func:`compute_metrics`.
        model_name: Printed in the header.
    """
    sep = "─" * 46
    header = f"  {'Metric':<26}  {'Value':>10}"
    display = [
        ("Accuracy",           metrics["accuracy"]),
        ("Precision (binary)", metrics["precision_bin"]),
        ("Recall (binary)",    metrics["recall_bin"]),
        ("F1 (binary)",        metrics["f1_bin"]),
        ("Precision (macro)",  metrics["precision_macro"]),
        ("Recall (macro)",     metrics["recall_macro"]),
        ("F1 (macro)",         metrics["f1_macro"]),
        ("ROC-AUC",            metrics["roc_auc"]),
        ("Avg Precision (PR)", metrics["avg_precision"]),
        ("True Negatives",     metrics["true_negatives"]),
        ("False Positives",    metrics["false_positives"]),
        ("False Negatives",    metrics["false_negatives"]),
        ("True Positives",     metrics["true_positives"]),
    ]
    rows = "\n".join(
        f"  {name:<26}  {val:>10.4f}" if isinstance(val, float) and val < 100
        else f"  {name:<26}  {int(val):>10}"
        for name, val in display
    )
    logger.info(
        "\n%s\n  Evaluation: %s\n%s\n%s\n%s",
        sep, model_name.upper(), sep, rows, sep,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Employee Attrition — Model Evaluation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Path to a .pkl pipeline file. Defaults to config.MODEL_FILE.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to save evaluation plots. Defaults to a temp dir.",
    )
    parser.add_argument(
        "--log-mlflow",
        action="store_true",
        default=False,
        help="Log metrics and plots to MLflow.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point for standalone evaluation."""
    args = _parse_args()

    logger.info("=== Evaluation pipeline start ===")

    pipeline   = load_model(args.model_path)
    X_test, y_test = load_test_data()

    metrics    = compute_metrics(pipeline, X_test, y_test)
    model_name = getattr(args.model_path, "stem", "model") if args.model_path else "best_model"
    plot_paths = generate_all_plots(
        pipeline, X_test, y_test, metrics,
        output_dir=args.output_dir,
        model_name=model_name,
    )
    print_summary(metrics, model_name=model_name)

    if args.log_mlflow:
        log_metrics_to_mlflow(metrics, plot_paths=plot_paths)

    # Persist metrics to models/metrics.json so the API /model-info can serve them
    import json
    metrics_out = MODELS_DIR / "metrics.json"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(metrics_out, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    logger.info("Saved metrics → %s", metrics_out)

    logger.info("=== Evaluation pipeline complete ===")


if __name__ == "__main__":
    main()
