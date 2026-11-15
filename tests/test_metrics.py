import numpy as np
import pytest

from mlimputer.evaluation.metrics import MetricsCalculator, MetricsResult
from mlimputer.utils.constants import ProblemType


class TestMetricsResult:
    def test_to_dataframe(self):
        result = MetricsResult(
            problem_type=ProblemType.REGRESSION,
            metrics={"mae": 0.5, "rmse": 0.8},
        )
        df = result.to_dataframe()
        assert "mae" in df.columns
        assert df.iloc[0]["mae"] == 0.5

    def test_to_dict(self):
        result = MetricsResult(
            problem_type=ProblemType.REGRESSION,
            metrics={"mae": 0.5},
        )
        d = result.to_dict()
        assert d["problem_type"] == "regression"
        assert d["metrics"]["mae"] == 0.5


class TestRegressionMetrics:
    def test_perfect_predictions(self):
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = MetricsCalculator.calculate_regression_metrics(y_true, y_pred)
        assert result.metrics["mae"] == 0.0
        assert result.metrics["rmse"] == 0.0
        assert result.metrics["r2"] == 1.0
        assert result.problem_type == ProblemType.REGRESSION

    def test_imperfect_predictions(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.5, 2.5, 3.5])
        result = MetricsCalculator.calculate_regression_metrics(y_true, y_pred)
        assert result.metrics["mae"] == pytest.approx(0.5)
        assert result.metrics["rmse"] == pytest.approx(0.5)

    def test_contains_expected_keys(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.1, 2.1, 3.1])
        result = MetricsCalculator.calculate_regression_metrics(y_true, y_pred)
        assert set(result.metrics.keys()) == {"mae", "mse", "rmse", "r2", "mape"}

    def test_mse_matches_rmse_squared(self):
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([1.5, 2.5, 2.5, 3.5])
        result = MetricsCalculator.calculate_regression_metrics(y_true, y_pred)
        assert result.metrics["mse"] == pytest.approx(result.metrics["rmse"] ** 2)


class TestBinaryMetrics:
    def test_perfect_predictions(self):
        y_true = np.array([0, 1, 0, 1, 1])
        y_pred = np.array([0, 1, 0, 1, 1])
        result = MetricsCalculator.calculate_binary_metrics(y_true, y_pred)
        assert result.metrics["accuracy"] == 1.0
        assert result.metrics["f1"] == 1.0
        assert result.problem_type == ProblemType.BINARY_CLASSIFICATION

    def test_contains_expected_keys(self):
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 1, 0])
        result = MetricsCalculator.calculate_binary_metrics(y_true, y_pred)
        assert set(result.metrics.keys()) == {"accuracy", "precision", "recall", "f1"}

    def test_pos_label_inferred_for_minus_one_one_labels(self):
        # pos_label is inferred from the labels, not assumed to be 1.
        y_true = np.array([-1, 1, -1, 1, 1])
        y_pred = np.array([-1, 1, -1, 1, -1])
        result = MetricsCalculator.calculate_binary_metrics(y_true, y_pred)
        assert result.metrics["accuracy"] == pytest.approx(0.8)
        assert 0.0 <= result.metrics["f1"] <= 1.0

    def test_pos_label_inferred_for_string_labels(self):
        y_true = np.array(["no", "yes", "no", "yes"])
        y_pred = np.array(["no", "yes", "yes", "yes"])
        result = MetricsCalculator.calculate_binary_metrics(y_true, y_pred)
        assert result.metrics["accuracy"] == pytest.approx(0.75)


class TestMulticlassMetrics:
    def test_perfect_predictions(self):
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 2, 0, 1, 2])
        result = MetricsCalculator.calculate_multiclass_metrics(y_true, y_pred)
        assert result.metrics["accuracy"] == 1.0
        assert result.problem_type == ProblemType.MULTICLASS_CLASSIFICATION

    def test_contains_expected_keys(self):
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 2, 1, 0, 1, 2])
        result = MetricsCalculator.calculate_multiclass_metrics(y_true, y_pred)
        assert set(result.metrics.keys()) == {"accuracy", "precision", "recall", "f1"}


class TestGetPrimaryMetric:
    def test_regression(self):
        metric = MetricsCalculator.get_primary_metric(ProblemType.REGRESSION)
        assert metric == "Mean Absolute Error"

    def test_binary(self):
        metric = MetricsCalculator.get_primary_metric(ProblemType.BINARY_CLASSIFICATION)
        assert metric == "F1"

    def test_multiclass(self):
        metric = MetricsCalculator.get_primary_metric(ProblemType.MULTICLASS_CLASSIFICATION)
        assert metric == "F1"


class TestGetMetricDirection:
    def test_minimize_metrics(self):
        assert MetricsCalculator.get_metric_direction("Mean Absolute Error") == "minimize"
        assert MetricsCalculator.get_metric_direction("Root Mean Squared Error") == "minimize"

    def test_maximize_metrics(self):
        assert MetricsCalculator.get_metric_direction("F1") == "maximize"
        assert MetricsCalculator.get_metric_direction("Accuracy") == "maximize"
        assert MetricsCalculator.get_metric_direction("R2 Score") == "maximize"
