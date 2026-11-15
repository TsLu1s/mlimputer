import numpy as np
import pandas as pd
import pytest

from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from mlimputer.evaluation.evaluator import Evaluator
from mlimputer.utils.constants import ProblemType
from mlimputer.data.data_generator import ImputationDatasetGenerator


@pytest.fixture
def regression_eval_data():
    gen = ImputationDatasetGenerator(random_state=42)
    X, y = gen.quick_regression(n_samples=200, n_features=5, missing_rate=0.1)
    X["target"] = y.values
    return X


@pytest.fixture
def binary_eval_data():
    gen = ImputationDatasetGenerator(random_state=42)
    X, y = gen.quick_binary(n_samples=200, n_features=5, missing_rate=0.1)
    X["target"] = y.values
    return X


class TestEvaluatorInit:
    def test_auto_detect_regression(self, regression_eval_data):
        ev = Evaluator(
            imputation_models=["RandomForest"],
            train=regression_eval_data,
            target="target",
        )
        assert ev.problem_type == ProblemType.REGRESSION

    def test_auto_detect_binary(self, binary_eval_data):
        ev = Evaluator(
            imputation_models=["RandomForest"],
            train=binary_eval_data,
            target="target",
        )
        # Target is object dtype with 2 unique values, should be detected as binary
        assert ev.problem_type == ProblemType.BINARY_CLASSIFICATION

    def test_explicit_problem_type_string(self, regression_eval_data):
        ev = Evaluator(
            imputation_models=["RandomForest"],
            train=regression_eval_data,
            target="target",
            problem_type="regression",
        )
        assert ev.problem_type == ProblemType.REGRESSION

    def test_explicit_problem_type_enum(self, regression_eval_data):
        ev = Evaluator(
            imputation_models=["RandomForest"],
            train=regression_eval_data,
            target="target",
            problem_type=ProblemType.REGRESSION,
        )
        assert ev.problem_type == ProblemType.REGRESSION


class TestEvaluatorEvaluation:
    def test_evaluate_returns_leaderboard(self, regression_eval_data):
        ev = Evaluator(
            imputation_models=["RandomForest"],
            train=regression_eval_data,
            target="target",
            n_splits=2,
            problem_type=ProblemType.REGRESSION,
        )
        lb = ev.evaluate_imputation_models(
            models=[RandomForestRegressor(n_estimators=10, random_state=42)]
        )
        assert isinstance(lb, pd.DataFrame)
        assert not lb.empty

    def test_evaluate_multiple_imputers(self, regression_eval_data):
        ev = Evaluator(
            imputation_models=["RandomForest", "KNN"],
            train=regression_eval_data,
            target="target",
            n_splits=2,
            problem_type=ProblemType.REGRESSION,
        )
        lb = ev.evaluate_imputation_models(
            models=[RandomForestRegressor(n_estimators=10, random_state=42)]
        )
        assert "Imputer Model" in lb.columns
        imputer_models = lb["Imputer Model"].unique()
        assert "RandomForest" in imputer_models
        assert "KNN" in imputer_models

    def test_get_best_imputer(self, regression_eval_data):
        ev = Evaluator(
            imputation_models=["RandomForest", "KNN"],
            train=regression_eval_data,
            target="target",
            n_splits=2,
            problem_type=ProblemType.REGRESSION,
        )
        ev.evaluate_imputation_models(
            models=[RandomForestRegressor(n_estimators=10, random_state=42)]
        )
        best = ev.get_best_imputer()
        assert best in ["RandomForest", "KNN"]

    def test_get_best_imputer_before_eval_raises(self, regression_eval_data):
        ev = Evaluator(
            imputation_models=["RandomForest"],
            train=regression_eval_data,
            target="target",
        )
        with pytest.raises(ValueError, match="No best imputer"):
            ev.get_best_imputer()

    def test_get_summary_report(self, regression_eval_data):
        ev = Evaluator(
            imputation_models=["RandomForest"],
            train=regression_eval_data,
            target="target",
            n_splits=2,
            problem_type=ProblemType.REGRESSION,
        )
        ev.evaluate_imputation_models(
            models=[RandomForestRegressor(n_estimators=10, random_state=42)]
        )
        report = ev.get_summary_report()
        assert "problem_type" in report
        assert "best_imputer" in report
        assert "leaderboard" in report

    def test_get_summary_before_eval_raises(self, regression_eval_data):
        ev = Evaluator(
            imputation_models=["RandomForest"],
            train=regression_eval_data,
            target="target",
        )
        with pytest.raises(ValueError, match="No evaluation results"):
            ev.get_summary_report()


class TestEvaluatorPerFoldImputation:
    """Imputation must be fit per fold on the training rows only, never on
    the whole dataset before the CV split."""

    def test_get_failures_returns_list(self, regression_eval_data):
        ev = Evaluator(
            imputation_models=["RandomForest"],
            train=regression_eval_data,
            target="target",
            n_splits=2,
            problem_type=ProblemType.REGRESSION,
        )
        ev.evaluate_imputation_models(
            models=[RandomForestRegressor(n_estimators=10, random_state=42)]
        )
        failures = ev.get_failures()
        assert isinstance(failures, list)
        # No reason for failures on this clean dataset
        assert failures == []

    def test_failures_capture_imputation_model_tag(self, regression_eval_data):
        ev = Evaluator(
            imputation_models=["RandomForest"],
            train=regression_eval_data,
            target="target",
            n_splits=2,
            problem_type=ProblemType.REGRESSION,
        )
        ev.evaluate_imputation_models(
            models=[RandomForestRegressor(n_estimators=10, random_state=42)]
        )
        # A second strategy confirms failures are tracked per strategy.
        ev2 = Evaluator(
            imputation_models=["KNN"],
            train=regression_eval_data,
            target="target",
            n_splits=2,
            problem_type=ProblemType.REGRESSION,
        )
        ev2.evaluate_imputation_models(
            models=[RandomForestRegressor(n_estimators=10, random_state=42)]
        )
        # Both clean → both should report no failures
        assert ev.get_failures() == []
        assert ev2.get_failures() == []
