"""
data_preprocessing.py
=====================
Loads raw IBM HR-attrition data, cleans it, builds a scikit-learn
ColumnTransformer, performs a stratified train/test split, optionally
applies SMOTE to the training set, and writes the processed artefacts.

Outputs
-------
data/processed/train.csv   — raw-feature training split (before transformer)
data/processed/test.csv    — raw-feature test split
models/preprocessor.pkl    — fitted ColumnTransformer

Usage
-----
    # default: class_weight strategy (no SMOTE dependency required)
    python -m src.data_preprocessing

    # explicit strategy
    python -m src.data_preprocessing --imbalance smote
    python -m src.data_preprocessing --imbalance class_weight
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    COLUMNS_TO_DROP,
    IMBALANCE_STRATEGY,
    LOG_FORMAT,
    LOG_LEVEL,
    MODELS_DIR,
    NUMERIC_FEATURES,
    POSITIVE_LABEL,
    PREPROCESSOR_FILE,
    RANDOM_SEED,
    RAW_DATA_FILE,
    TARGET_COLUMN,
    TEST_FILE,
    TEST_SIZE,
    TRAIN_FILE,
)

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Column lists (re-exported from config for callers that import from here)
# ------------------------------------------------------------------
ALL_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# ------------------------------------------------------------------
# Step 1 — Load
# ------------------------------------------------------------------
def load_data(path: Optional[Path] = None) -> pd.DataFrame:
    """Load the raw CSV and return a DataFrame.

    Args:
        path: Path to the CSV file. Defaults to ``config.RAW_DATA_FILE``.

    Returns:
        Raw DataFrame with original dtypes.

    Raises:
        FileNotFoundError: If *path* does not exist.
    """
    source = Path(path) if path is not None else RAW_DATA_FILE
    if not source.exists():
        raise FileNotFoundError(f"Raw data file not found: {source}")
    df = pd.read_csv(source)
    logger.info("Loaded %d rows × %d columns from %s", len(df), df.shape[1], source)
    return df


# ------------------------------------------------------------------
# Step 2 — Clean
# ------------------------------------------------------------------
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop useless columns and encode the target label.

    Transformations applied (in order):
    1. Drop columns listed in ``config.COLUMNS_TO_DROP``.
    2. Map ``TARGET_COLUMN`` "Yes" → 1, "No" → 0.

    Args:
        df: Raw DataFrame as returned by :func:`load_data`.

    Returns:
        Cleaned DataFrame. The original frame is not modified.
    """
    df = df.copy()

    # Drop constant / ID columns
    to_drop = [c for c in COLUMNS_TO_DROP if c in df.columns]
    df = df.drop(columns=to_drop)
    logger.info("Dropped %d columns: %s", len(to_drop), to_drop)

    # Encode target
    if df[TARGET_COLUMN].dtype == object or pd.api.types.is_string_dtype(df[TARGET_COLUMN]):
        mapping = {POSITIVE_LABEL: 1}
        # any label that is not the positive class → 0
        df[TARGET_COLUMN] = df[TARGET_COLUMN].map(lambda v: 1 if v == POSITIVE_LABEL else 0)
        logger.info(
            "Encoded '%s': '%s'→1, everything else→0", TARGET_COLUMN, POSITIVE_LABEL
        )

    missing = df.isnull().sum().sum()
    if missing:
        logger.warning("Found %d missing values after cleaning — check the raw data", missing)
    else:
        logger.info("No missing values after cleaning")

    return df


# ------------------------------------------------------------------
# Step 3 — Preprocessor
# ------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    """Build an *unfitted* ColumnTransformer.

    Transformations:
    - Numeric columns → ``StandardScaler``
    - Categorical columns → ``OneHotEncoder(handle_unknown="ignore", sparse_output=False)``

    Returns:
        Unfitted :class:`sklearn.compose.ColumnTransformer`.
    """
    numeric_pipeline = Pipeline(
        steps=[("scaler", StandardScaler())],
        memory=None,
    )
    categorical_pipeline = Pipeline(
        steps=[
            (
                "ohe",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            )
        ],
        memory=None,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",   # silently drop any unlisted columns
        verbose_feature_names_out=False,
    )
    logger.info(
        "Built ColumnTransformer: %d numeric + %d categorical features",
        len(NUMERIC_FEATURES),
        len(CATEGORICAL_FEATURES),
    )
    return preprocessor


# ------------------------------------------------------------------
# Step 4 — Split
# ------------------------------------------------------------------
def split_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split.

    Args:
        df: Cleaned DataFrame (target already encoded as 0/1).

    Returns:
        Tuple ``(X_train, X_test, y_train, y_test)``.
    """
    X = df[ALL_FEATURES]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y,
    )
    logger.info(
        "Split: train=%d (pos=%.1f%%)  test=%d (pos=%.1f%%)",
        len(X_train),
        y_train.mean() * 100,
        len(X_test),
        y_test.mean() * 100,
    )
    return X_train, X_test, y_train, y_test


# ------------------------------------------------------------------
# Step 5 — Optional SMOTE
# ------------------------------------------------------------------
def apply_smote(
    X_train: pd.DataFrame, y_train: pd.Series, preprocessor: ColumnTransformer
) -> tuple[pd.DataFrame, pd.Series]:
    """Apply SMOTE oversampling **after** fitting and transforming X_train.

    The fitted ``preprocessor`` is applied to X_train first; SMOTE then
    operates on the dense array.  Returns the oversampled array still as a
    DataFrame so downstream code stays consistent.

    Args:
        X_train: Raw (unscaled) training features.
        y_train: Binary training labels.
        preprocessor: **Already fitted** ColumnTransformer.

    Returns:
        Tuple ``(X_resampled_df, y_resampled_series)``.

    Raises:
        ImportError: If ``imbalanced-learn`` is not installed.
    """
    try:
        from imblearn.over_sampling import SMOTE  # type: ignore[import]
    except ImportError as exc:
        raise ImportError(
            "imbalanced-learn is required for SMOTE. "
            "Install it with: pip install imbalanced-learn"
        ) from exc

    X_transformed = preprocessor.transform(X_train)
    smote = SMOTE(random_state=RANDOM_SEED)
    X_res, y_res = smote.fit_resample(X_transformed, y_train)
    logger.info(
        "SMOTE: %d → %d training samples (class 1 count: %d → %d)",
        len(y_train),
        len(y_res),
        y_train.sum(),
        int(y_res.sum()),
    )
    feature_names = preprocessor.get_feature_names_out()
    return pd.DataFrame(X_res, columns=feature_names), pd.Series(y_res, name=TARGET_COLUMN)


# ------------------------------------------------------------------
# Step 6 — Save
# ------------------------------------------------------------------
def save_splits(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> None:
    """Persist raw-feature train/test CSVs to ``data/processed/``.

    The target column is included in each file for convenience.

    Args:
        X_train: Training feature matrix.
        X_test: Test feature matrix.
        y_train: Training labels.
        y_test: Test labels.
    """
    TRAIN_FILE.parent.mkdir(parents=True, exist_ok=True)

    train_df = X_train.copy()
    train_df[TARGET_COLUMN] = y_train.values
    train_df.to_csv(TRAIN_FILE, index=False)
    logger.info("Saved training split → %s  (%d rows)", TRAIN_FILE, len(train_df))

    test_df = X_test.copy()
    test_df[TARGET_COLUMN] = y_test.values
    test_df.to_csv(TEST_FILE, index=False)
    logger.info("Saved test split → %s  (%d rows)", TEST_FILE, len(test_df))


def save_preprocessor(preprocessor: ColumnTransformer) -> None:
    """Serialise the fitted preprocessor to ``models/preprocessor.pkl``.

    Args:
        preprocessor: Fitted ColumnTransformer.
    """
    PREPROCESSOR_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, PREPROCESSOR_FILE)
    logger.info("Saved preprocessor → %s", PREPROCESSOR_FILE)


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------
def run_pipeline(imbalance: str = IMBALANCE_STRATEGY) -> None:
    """Execute the full preprocessing pipeline.

    Args:
        imbalance: One of ``"class_weight"`` or ``"smote"``.
    """
    imbalance = imbalance.lower().strip()
    if imbalance not in {"class_weight", "smote"}:
        raise ValueError(f"Unknown imbalance strategy '{imbalance}'. Use 'class_weight' or 'smote'.")

    logger.info("=== Preprocessing pipeline start (strategy: %s) ===", imbalance)

    df = load_data()
    df = clean_data(df)
    X_train, X_test, y_train, y_test = split_data(df)

    preprocessor = build_preprocessor()
    preprocessor.fit(X_train)
    logger.info("Preprocessor fitted on training set")

    if imbalance == "smote":
        logger.info("Applying SMOTE oversampling …")
        # SMOTE produces a transformed dense array; we save those as processed files
        X_train_smote, y_train_smote = apply_smote(X_train, y_train, preprocessor)
        feature_names = list(preprocessor.get_feature_names_out())

        TRAIN_FILE.parent.mkdir(parents=True, exist_ok=True)
        train_smote = X_train_smote.copy()
        train_smote[TARGET_COLUMN] = y_train_smote.values
        train_smote.to_csv(TRAIN_FILE, index=False)
        logger.info("Saved SMOTE-resampled training split → %s", TRAIN_FILE)

        # Test set: transform only (no SMOTE)
        X_test_arr = preprocessor.transform(X_test)
        test_smote = pd.DataFrame(X_test_arr, columns=feature_names)
        test_smote[TARGET_COLUMN] = y_test.values
        test_smote.to_csv(TEST_FILE, index=False)
        logger.info("Saved transformed test split → %s", TEST_FILE)
    else:
        # class_weight: save raw feature CSVs; the model handles imbalance internally
        save_splits(X_train, X_test, y_train, y_test)

    save_preprocessor(preprocessor)
    logger.info("=== Preprocessing pipeline complete ===")


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Employee Attrition — Data Preprocessing")
    parser.add_argument(
        "--imbalance",
        choices=["class_weight", "smote"],
        default=IMBALANCE_STRATEGY,
        help="Strategy for handling class imbalance (default: %(default)s)",
    )
    args = parser.parse_args()
    run_pipeline(imbalance=args.imbalance)


if __name__ == "__main__":
    main()
