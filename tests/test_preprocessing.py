"""
tests/test_preprocessing.py
============================
Unit tests for src/data_preprocessing.py.

Coverage targets:
  • load_data         — missing file, valid file
  • clean_data        — constant-column removal, target encoding, no nulls,
                        idempotency
  • build_preprocessor — type, feature-name output, fit/transform shape
  • split_data         — sizes, stratification, no data-leakage (disjoint indices)
  • save_splits        — files created, round-trip content

Run:
    pytest tests/test_preprocessing.py -v
"""

from __future__ import annotations

import pandas as pd
import numpy as np
import pytest
from pathlib import Path
from sklearn.compose import ColumnTransformer

from src.config import (
    COLUMNS_TO_DROP,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    TARGET_COLUMN,
    TEST_SIZE,
    POSITIVE_LABEL,
)
from src.data_preprocessing import (
    ALL_FEATURES,
    build_preprocessor,
    clean_data,
    load_data,
    save_splits,
    split_data,
)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

def _make_raw_df(n: int = 50) -> pd.DataFrame:
    """Return a minimal DataFrame that mirrors the IBM HR CSV structure.

    Includes all columns that appear in the real CSV so ``clean_data`` and
    ``split_data`` operate correctly without hitting missing-column errors.
    """
    rng = np.random.default_rng(0)

    # Build the full 35-column skeleton
    data: dict = {
        # Constant / ID cols (should be dropped)
        "EmployeeCount":  [1] * n,
        "EmployeeNumber": list(range(1, n + 1)),
        "Over18":         ["Y"] * n,
        "StandardHours":  [80] * n,
        # Target
        TARGET_COLUMN: (["Yes"] * (n // 5)) + (["No"] * (n - n // 5)),
        # Numeric features
        "Age":                       rng.integers(18, 60, n).tolist(),
        "DailyRate":                 rng.integers(100, 1500, n).tolist(),
        "DistanceFromHome":          rng.integers(1, 30, n).tolist(),
        "Education":                 rng.integers(1, 5, n).tolist(),
        "EnvironmentSatisfaction":   rng.integers(1, 4, n).tolist(),
        "HourlyRate":                rng.integers(30, 100, n).tolist(),
        "JobInvolvement":            rng.integers(1, 4, n).tolist(),
        "JobLevel":                  rng.integers(1, 5, n).tolist(),
        "JobSatisfaction":           rng.integers(1, 4, n).tolist(),
        "MonthlyIncome":             rng.integers(2000, 20000, n).tolist(),
        "MonthlyRate":               rng.integers(2000, 27000, n).tolist(),
        "NumCompaniesWorked":        rng.integers(0, 9, n).tolist(),
        "PercentSalaryHike":         rng.integers(11, 25, n).tolist(),
        "PerformanceRating":         rng.integers(3, 4, n).tolist(),
        "RelationshipSatisfaction":  rng.integers(1, 4, n).tolist(),
        "StockOptionLevel":          rng.integers(0, 3, n).tolist(),
        "TotalWorkingYears":         rng.integers(0, 40, n).tolist(),
        "TrainingTimesLastYear":     rng.integers(0, 6, n).tolist(),
        "WorkLifeBalance":           rng.integers(1, 4, n).tolist(),
        "YearsAtCompany":            rng.integers(0, 40, n).tolist(),
        "YearsInCurrentRole":        rng.integers(0, 18, n).tolist(),
        "YearsSinceLastPromotion":   rng.integers(0, 15, n).tolist(),
        "YearsWithCurrManager":      rng.integers(0, 17, n).tolist(),
        # Categorical features
        "BusinessTravel":  rng.choice(["Travel_Rarely", "Travel_Frequently", "Non-Travel"], n).tolist(),
        "Department":      rng.choice(["Sales", "Research & Development", "Human Resources"], n).tolist(),
        "EducationField":  rng.choice(["Life Sciences", "Medical", "Marketing", "Technical Degree", "Human Resources", "Other"], n).tolist(),
        "Gender":          rng.choice(["Male", "Female"], n).tolist(),
        "JobRole":         rng.choice(["Sales Executive", "Research Scientist", "Laboratory Technician",
                                       "Manufacturing Director", "Healthcare Representative",
                                       "Manager", "Sales Representative", "Research Director",
                                       "Human Resources"], n).tolist(),
        "MaritalStatus":   rng.choice(["Single", "Married", "Divorced"], n).tolist(),
        "OverTime":        rng.choice(["Yes", "No"], n).tolist(),
    }
    return pd.DataFrame(data)


# ---------------------------------------------------------------------------
# TestLoadData
# ---------------------------------------------------------------------------

class TestLoadData:
    """Tests for load_data()."""

    def test_raises_for_missing_file(self, tmp_path: Path) -> None:
        """FileNotFoundError for a path that does not exist."""
        ghost = tmp_path / "nonexistent.csv"
        with pytest.raises(FileNotFoundError, match="Raw data file not found"):
            load_data(ghost)

    def test_returns_dataframe_for_valid_file(self, tmp_path: Path) -> None:
        """Returns a non-empty DataFrame when the file exists."""
        df = _make_raw_df(10)
        csv_path = tmp_path / "data.csv"
        df.to_csv(csv_path, index=False)

        result = load_data(csv_path)

        assert isinstance(result, pd.DataFrame)
        assert len(result) == 10

    def test_all_original_columns_present(self, tmp_path: Path) -> None:
        """Every column written to the CSV is returned."""
        df = _make_raw_df(20)
        csv_path = tmp_path / "data.csv"
        df.to_csv(csv_path, index=False)

        result = load_data(csv_path)

        assert set(df.columns) == set(result.columns)


# ---------------------------------------------------------------------------
# TestCleanData
# ---------------------------------------------------------------------------

class TestCleanData:
    """Tests for clean_data()."""

    def test_drops_all_configured_columns(self) -> None:
        """Every column in COLUMNS_TO_DROP must be absent after cleaning."""
        df = _make_raw_df(40)
        result = clean_data(df)

        for col in COLUMNS_TO_DROP:
            assert col not in result.columns, f"Column '{col}' was not dropped"

    def test_target_encoded_as_binary_integers(self) -> None:
        """TARGET_COLUMN must contain only 0 and 1 after cleaning."""
        df = _make_raw_df(40)
        result = clean_data(df)

        assert result[TARGET_COLUMN].isin({0, 1}).all(), (
            f"Non-binary values in target: {result[TARGET_COLUMN].unique()}"
        )

    def test_positive_label_maps_to_one(self) -> None:
        """'Yes' rows must map to 1."""
        df = _make_raw_df(40)
        yes_mask_before = df[TARGET_COLUMN] == POSITIVE_LABEL
        result = clean_data(df)

        assert (result.loc[yes_mask_before.values, TARGET_COLUMN] == 1).all()

    def test_negative_label_maps_to_zero(self) -> None:
        """'No' rows must map to 0."""
        df = _make_raw_df(40)
        no_mask_before = df[TARGET_COLUMN] != POSITIVE_LABEL
        result = clean_data(df)

        assert (result.loc[no_mask_before.values, TARGET_COLUMN] == 0).all()

    def test_no_missing_values_after_cleaning(self) -> None:
        """clean_data must produce a frame with zero NaN values."""
        df = _make_raw_df(50)
        result = clean_data(df)

        total_nulls = result.isnull().sum().sum()
        assert total_nulls == 0, f"Found {total_nulls} null values after cleaning"

    def test_does_not_mutate_input(self) -> None:
        """clean_data must not modify the original DataFrame."""
        df = _make_raw_df(20)
        original_cols = df.columns.tolist()
        original_target_vals = df[TARGET_COLUMN].tolist()

        clean_data(df)

        assert df.columns.tolist() == original_cols
        assert df[TARGET_COLUMN].tolist() == original_target_vals

    def test_all_features_retained(self) -> None:
        """Every feature in ALL_FEATURES must remain after cleaning."""
        df = _make_raw_df(40)
        result = clean_data(df)

        for col in ALL_FEATURES:
            assert col in result.columns, f"Feature '{col}' missing after clean_data"

    def test_row_count_unchanged(self) -> None:
        """clean_data must not drop any rows."""
        df = _make_raw_df(50)
        result = clean_data(df)

        assert len(result) == len(df)


# ---------------------------------------------------------------------------
# TestBuildPreprocessor
# ---------------------------------------------------------------------------

class TestBuildPreprocessor:
    """Tests for build_preprocessor()."""

    def test_returns_column_transformer(self) -> None:
        """Return type must be ColumnTransformer."""
        preprocessor = build_preprocessor()
        assert isinstance(preprocessor, ColumnTransformer)

    def test_has_num_and_cat_transformers(self) -> None:
        """ColumnTransformer must have exactly two named steps: 'num' and 'cat'."""
        preprocessor = build_preprocessor()
        names = [name for name, _, _ in preprocessor.transformers]
        assert "num" in names
        assert "cat" in names

    def test_fit_transform_shape(self) -> None:
        """Output column count must equal numeric features + OHE output columns."""
        df    = _make_raw_df(80)
        clean = clean_data(df)
        X     = clean[ALL_FEATURES]

        preprocessor = build_preprocessor()
        X_transformed = preprocessor.fit_transform(X)

        # We know from EDA: 23 numeric + 28 OHE = 51 total
        # But we don't hardcode that here — just check it's > the raw count
        n_numeric = len(NUMERIC_FEATURES)
        assert X_transformed.shape[0] == len(X), "Row count must be preserved"
        assert X_transformed.shape[1] > n_numeric, (
            "OHE should expand the feature space beyond raw numeric count"
        )

    def test_no_nans_in_transformed_output(self) -> None:
        """fit_transform must produce a fully dense, NaN-free array."""
        df    = _make_raw_df(80)
        clean = clean_data(df)
        X     = clean[ALL_FEATURES]

        preprocessor = build_preprocessor()
        X_transformed = preprocessor.fit_transform(X)

        assert not np.isnan(X_transformed).any(), "NaNs found in transformed output"

    def test_feature_names_out_non_empty(self) -> None:
        """get_feature_names_out() must return a non-empty list after fitting."""
        df    = _make_raw_df(80)
        clean = clean_data(df)
        X     = clean[ALL_FEATURES]

        preprocessor = build_preprocessor()
        preprocessor.fit(X)
        names = preprocessor.get_feature_names_out()

        assert len(names) > 0

    def test_handles_unseen_categories(self) -> None:
        """handle_unknown='ignore' — unseen categories must not raise an error."""
        df_train = _make_raw_df(80)
        clean    = clean_data(df_train)
        X_train  = clean[ALL_FEATURES]

        preprocessor = build_preprocessor()
        preprocessor.fit(X_train)

        # Inject a never-seen category
        df_new = _make_raw_df(10)
        df_new = clean_data(df_new)
        df_new["Department"] = "Unknown_Dept"
        X_new = df_new[ALL_FEATURES]

        # Must not raise
        X_transformed = preprocessor.transform(X_new)
        assert X_transformed.shape[0] == 10


# ---------------------------------------------------------------------------
# TestSplitData
# ---------------------------------------------------------------------------

class TestSplitData:
    """Tests for split_data()."""

    def _cleaned(self, n: int = 200) -> pd.DataFrame:
        return clean_data(_make_raw_df(n))

    def test_correct_total_rows(self) -> None:
        """Train + test rows must sum to the total row count."""
        df = self._cleaned(200)
        X_train, X_test, y_train, y_test = split_data(df)

        assert len(X_train) + len(X_test) == len(df)

    def test_test_size_approximately_correct(self) -> None:
        """Test fraction should be within ±2 pp of configured TEST_SIZE."""
        df = self._cleaned(500)
        _, X_test, _, _ = split_data(df)

        actual_test_frac = len(X_test) / 500
        assert abs(actual_test_frac - TEST_SIZE) < 0.02, (
            f"Expected ≈{TEST_SIZE:.0%} test, got {actual_test_frac:.2%}"
        )

    def test_stratification_preserves_class_ratio(self) -> None:
        """Positive-class ratio in train and test must be within ±3 pp of each other."""
        df = self._cleaned(500)
        _, _, y_train, y_test = split_data(df)

        train_rate = y_train.mean()
        test_rate  = y_test.mean()
        assert abs(train_rate - test_rate) < 0.03, (
            f"Stratification failed: train_rate={train_rate:.3f}, test_rate={test_rate:.3f}"
        )

    def test_no_overlap_between_train_and_test(self) -> None:
        """Train and test index sets must be disjoint."""
        df = self._cleaned(200)
        X_train, X_test, _, _ = split_data(df)

        overlap = set(X_train.index) & set(X_test.index)
        assert len(overlap) == 0, f"Data leakage: {len(overlap)} shared indices"

    def test_all_feature_columns_present(self) -> None:
        """Every column in ALL_FEATURES must appear in both splits."""
        df = self._cleaned(200)
        X_train, X_test, _, _ = split_data(df)

        for col in ALL_FEATURES:
            assert col in X_train.columns, f"'{col}' missing from X_train"
            assert col in X_test.columns,  f"'{col}' missing from X_test"

    def test_target_not_in_feature_matrix(self) -> None:
        """TARGET_COLUMN must not appear in X_train or X_test."""
        df = self._cleaned(200)
        X_train, X_test, _, _ = split_data(df)

        assert TARGET_COLUMN not in X_train.columns
        assert TARGET_COLUMN not in X_test.columns

    def test_labels_are_binary(self) -> None:
        """y_train and y_test must contain only 0 and 1."""
        df = self._cleaned(200)
        _, _, y_train, y_test = split_data(df)

        assert set(y_train.unique()).issubset({0, 1})
        assert set(y_test.unique()).issubset({0, 1})


# ---------------------------------------------------------------------------
# TestSaveSplits
# ---------------------------------------------------------------------------

class TestSaveSplits:
    """Tests for save_splits()."""

    def _make_splits(self, n: int = 200):
        df = clean_data(_make_raw_df(n))
        return split_data(df)

    def test_creates_train_csv(self, tmp_path: Path, monkeypatch) -> None:
        """TRAIN_FILE must exist after save_splits() completes."""
        import src.data_preprocessing as dp_module

        monkeypatch.setattr(dp_module, "TRAIN_FILE", tmp_path / "train.csv")
        monkeypatch.setattr(dp_module, "TEST_FILE",  tmp_path / "test.csv")
        # Also patch the module-level import in save_splits
        import src.config as cfg_module
        monkeypatch.setattr(cfg_module, "TRAIN_FILE", tmp_path / "train.csv")
        monkeypatch.setattr(cfg_module, "TEST_FILE",  tmp_path / "test.csv")

        X_train, X_test, y_train, y_test = self._make_splits()
        dp_module.save_splits(X_train, X_test, y_train, y_test)

        assert (tmp_path / "train.csv").exists()

    def test_creates_test_csv(self, tmp_path: Path, monkeypatch) -> None:
        """TEST_FILE must exist after save_splits() completes."""
        import src.data_preprocessing as dp_module
        import src.config as cfg_module

        monkeypatch.setattr(dp_module, "TRAIN_FILE", tmp_path / "train.csv")
        monkeypatch.setattr(dp_module, "TEST_FILE",  tmp_path / "test.csv")
        monkeypatch.setattr(cfg_module, "TRAIN_FILE", tmp_path / "train.csv")
        monkeypatch.setattr(cfg_module, "TEST_FILE",  tmp_path / "test.csv")

        X_train, X_test, y_train, y_test = self._make_splits()
        dp_module.save_splits(X_train, X_test, y_train, y_test)

        assert (tmp_path / "test.csv").exists()

    def test_roundtrip_row_count(self, tmp_path: Path, monkeypatch) -> None:
        """CSV row count must match the original split size."""
        import src.data_preprocessing as dp_module
        import src.config as cfg_module

        train_path = tmp_path / "train.csv"
        test_path  = tmp_path / "test.csv"
        monkeypatch.setattr(dp_module, "TRAIN_FILE", train_path)
        monkeypatch.setattr(dp_module, "TEST_FILE",  test_path)
        monkeypatch.setattr(cfg_module, "TRAIN_FILE", train_path)
        monkeypatch.setattr(cfg_module, "TEST_FILE",  test_path)

        X_train, X_test, y_train, y_test = self._make_splits(200)
        dp_module.save_splits(X_train, X_test, y_train, y_test)

        saved_train = pd.read_csv(train_path)
        saved_test  = pd.read_csv(test_path)

        assert len(saved_train) == len(X_train)
        assert len(saved_test)  == len(X_test)

    def test_target_column_included_in_csv(self, tmp_path: Path, monkeypatch) -> None:
        """Saved CSV files must include the TARGET_COLUMN."""
        import src.data_preprocessing as dp_module
        import src.config as cfg_module

        train_path = tmp_path / "train.csv"
        test_path  = tmp_path / "test.csv"
        monkeypatch.setattr(dp_module, "TRAIN_FILE", train_path)
        monkeypatch.setattr(dp_module, "TEST_FILE",  test_path)
        monkeypatch.setattr(cfg_module, "TRAIN_FILE", train_path)
        monkeypatch.setattr(cfg_module, "TEST_FILE",  test_path)

        X_train, X_test, y_train, y_test = self._make_splits(200)
        dp_module.save_splits(X_train, X_test, y_train, y_test)

        for path in (train_path, test_path):
            df = pd.read_csv(path)
            assert TARGET_COLUMN in df.columns, (
                f"Target column '{TARGET_COLUMN}' missing from {path.name}"
            )
