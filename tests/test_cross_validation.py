import numpy as np
import pandas as pd
import pytest

from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from mlimputer.evaluation.cross_validation import CrossValidator, cross_validation
from mlimputer.utils.constants import (
    CrossValidationConfig,
    CrossValidationResult,
    ProblemType,
)


@pytest.fixture
def regression_cv_data():
    np.random.seed(42)
    n = 200
    X = pd.DataFrame(np.random.randn(n, 5), columns=[f"f{i}" for i in range(5)])
    y = X["f0"] * 2 + X["f1"] + np.random.randn(n) * 0.5
    X["target"] = y
    return X


@pytest.fixture
def binary_cv_data():
    np.random.seed(42)
    n = 200
    X = pd.DataFrame(np.random.randn(n, 5), columns=[f"f{i}" for i in range(5)])
    y = (X["f0"] + X["f1"] > 0).astype(int)
    X["target"] = y
    return X


@pytest.fixture
def multiclass_cv_data():
    np.random.seed(42)
    n = 300
    X = pd.DataFrame(np.random.randn(n, 5), columns=[f"f{i}" for i in range(5)])
    y = np.random.choice([0, 1, 2], n)
    X["target"] = y
    return X


class TestCrossValidatorRegression:
    def test_validate_returns_result(self, regression_cv_data):
        cv = CrossValidator(CrossValidationConfig(n_splits=3))
        result = cv.validate(
            X=regression_cv_data,
            target="target",
            models=[RandomForestRegressor(n_estimators=10, random_state=42)],
            problem_type=ProblemType.REGRESSION,
        )
        assert isinstance(result, CrossValidationResult)
        assert result.n_folds == 3

    def test_leaderboard_has_aggregate(self, regression_cv_data):
        cv = CrossValidator(CrossValidationConfig(n_splits=3))
        cv.validate(
            X=regression_cv_data,
            target="target",
            models=[RandomForestRegressor(n_estimators=10, random_state=42)],
            problem_type=ProblemType.REGRESSION,
        )
        lb = cv.get_leaderboard()
        assert "Aggregate" in lb["Fold"].values

    def test_leaderboard_contains_metrics(self, regression_cv_data):
        cv = CrossValidator(CrossValidationConfig(n_splits=3))
        cv.validate(
            X=regression_cv_data,
            target="target",
            models=[RandomForestRegressor(n_estimators=10, random_state=42)],
            problem_type=ProblemType.REGRESSION,
        )
        lb = cv.get_leaderboard()
        assert "mae" in lb.columns or "MAE Mean" in lb.columns


class TestCrossValidatorClassification:
    def test_binary(self, binary_cv_data):
        cv = CrossValidator(CrossValidationConfig(n_splits=3))
        result = cv.validate(
            X=binary_cv_data,
            target="target",
            models=[LogisticRegression(random_state=42, max_iter=200)],
            problem_type=ProblemType.BINARY_CLASSIFICATION,
        )
        assert result.n_folds == 3

    def test_multiclass(self, multiclass_cv_data):
        cv = CrossValidator(CrossValidationConfig(n_splits=3))
        result = cv.validate(
            X=multiclass_cv_data,
            target="target",
            models=[LogisticRegression(random_state=42, max_iter=200)],
            problem_type=ProblemType.MULTICLASS_CLASSIFICATION,
        )
        assert result.n_folds == 3

    def test_auto_detect_binary(self, binary_cv_data):
        cv = CrossValidator(CrossValidationConfig(n_splits=3))
        cv.validate(
            X=binary_cv_data,
            target="target",
            models=[LogisticRegression(random_state=42, max_iter=200)],
        )
        assert cv._problem_type == ProblemType.BINARY_CLASSIFICATION


class TestCrossValidatorEdgeCases:
    def test_empty_dataframe_raises(self):
        cv = CrossValidator()
        with pytest.raises(ValueError, match="empty"):
            cv.validate(X=pd.DataFrame(), target="t", models=[RandomForestRegressor()])

    def test_missing_target_raises(self):
        cv = CrossValidator()
        X = pd.DataFrame({"a": [1, 2, 3]})
        with pytest.raises(ValueError, match="Target column"):
            cv.validate(X=X, target="missing_col", models=[RandomForestRegressor()])

    def test_no_models_raises(self):
        cv = CrossValidator()
        X = pd.DataFrame({"a": [1, 2, 3], "target": [1, 2, 3]})
        with pytest.raises(ValueError, match="No models"):
            cv.validate(X=X, target="target", models=[])

    def test_leaderboard_before_validate_raises(self):
        cv = CrossValidator()
        with pytest.raises(ValueError, match="No results"):
            cv.get_leaderboard()

    def test_backward_compat_alias(self, regression_cv_data):
        cv = CrossValidator(CrossValidationConfig(n_splits=2))
        result = cv.cross_validate(
            X=regression_cv_data,
            target="target",
            models=[RandomForestRegressor(n_estimators=10, random_state=42)],
            problem_type=ProblemType.REGRESSION,
        )
        assert isinstance(result, CrossValidationResult)

    def test_string_problem_type(self, regression_cv_data):
        cv = CrossValidator(CrossValidationConfig(n_splits=2))
        result = cv.validate(
            X=regression_cv_data,
            target="target",
            models=[RandomForestRegressor(n_estimators=10, random_state=42)],
            problem_type="regression",
        )
        assert isinstance(result, CrossValidationResult)


class TestLegacyCrossValidation:
    def test_returns_dataframe(self, regression_cv_data):
        lb = cross_validation(
            X=regression_cv_data,
            target="target",
            n_splits=2,
            models=[RandomForestRegressor(n_estimators=10, random_state=42)],
        )
        assert isinstance(lb, pd.DataFrame)
        assert not lb.empty


class TestCrossValidatorPreprocessor:
    """Per-fold preprocessor enables leakage-free fitting; failures are
    collected instead of silently dropped."""

    def test_preprocessor_invoked_per_fold(self, regression_cv_data):
        call_log = []

        def preprocessor(X_train, X_val):
            call_log.append((len(X_train), len(X_val)))
            return X_train, X_val

        cv = CrossValidator(CrossValidationConfig(n_splits=3))
        cv.validate(
            X=regression_cv_data,
            target="target",
            models=[RandomForestRegressor(n_estimators=10, random_state=42)],
            problem_type=ProblemType.REGRESSION,
            preprocessor=preprocessor,
        )
        # Called once per fold
        assert len(call_log) == 3
        # Each fold's train/val sizes sum to total
        for n_train, n_val in call_log:
            assert n_train + n_val == len(regression_cv_data)

    def test_preprocessor_failure_recorded(self, regression_cv_data):
        def bad_preprocessor(X_train, X_val):
            raise RuntimeError("boom")

        cv = CrossValidator(CrossValidationConfig(n_splits=2, verbose=0))
        cv.validate(
            X=regression_cv_data,
            target="target",
            models=[RandomForestRegressor(n_estimators=10, random_state=42)],
            problem_type=ProblemType.REGRESSION,
            preprocessor=bad_preprocessor,
        )
        failures = cv.get_failures()
        assert len(failures) == 2
        for f in failures:
            assert f["stage"] == "preprocessor"
            assert "boom" in f["error"]
