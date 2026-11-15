import numpy as np
import pandas as pd

from typing import Any, Dict, Optional, Union
from dataclasses import dataclass

from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from mlimputer.utils.constants import (
    ProblemType,
    RegressionMetric,
    ClassificationMetric,
    MetricsComplement,
)


@dataclass
class MetricsResult:
    """Container for metrics results."""

    problem_type: Optional[ProblemType]
    metrics: Dict[str, float]
    metadata: Optional[Dict[str, Any]] = None

    def to_dataframe(self) -> pd.DataFrame:
        """Convert to DataFrame."""
        return pd.DataFrame([self.metrics])

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "problem_type": self.problem_type.value if self.problem_type is not None else None,
            "metrics": self.metrics,
            "metadata": self.metadata,
        }


class MetricsCalculator:
    """Calculate metrics for different problem types."""

    # Metric keys shown in uppercase in aggregate columns ("mae" -> "MAE Mean").
    _AGGREGATE_UPPERCASE = {
        "mae",
        "mse",
        "rmse",
        "r2",
        "mape",
        "accuracy",
        "precision",
        "recall",
        "f1",
    }

    # Full metric name (lowercased) -> leaderboard abbreviation.
    _FULL_TO_ABBREV = {
        "mean absolute error": "mae",
        "mean squared error": "mse",
        "root mean squared error": "rmse",
        "r2 score": "r2",
        "mean absolute percentage error": "mape",
        "explained variance score": "explained_variance",
        "max error": "max_error",
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "f1 score": "f1",
    }

    @staticmethod
    def to_abbreviation(metric_name: str) -> str:
        """Normalize any metric name (full or abbreviated) to its abbreviated key."""
        key = metric_name.lower()
        return MetricsCalculator._FULL_TO_ABBREV.get(key, key)

    @staticmethod
    def aggregate_display_name(metric_name: str) -> str:
        """Map a metric name to the prefix used in aggregate leaderboard columns.

        Accepts either the full name ('Mean Absolute Error') or the
        abbreviation ('mae'); standard metrics become uppercase ('MAE'),
        anything else is returned unchanged. Pairs with MetricAggregation,
        e.g. the full column is f"{aggregate_display_name(metric)} Mean".
        """
        key = MetricsCalculator.to_abbreviation(metric_name)
        return key.upper() if key in MetricsCalculator._AGGREGATE_UPPERCASE else metric_name

    @staticmethod
    def calculate_regression_metrics(
        y_true: Union[pd.Series, np.ndarray], y_pred: Union[pd.Series, np.ndarray]
    ) -> MetricsResult:
        """Calculate regression metrics with abbreviated keys."""
        mse = mean_squared_error(y_true, y_pred)
        return MetricsResult(
            metrics={
                "mae": mean_absolute_error(y_true, y_pred),
                "mse": mse,
                "rmse": float(np.sqrt(mse)),
                "r2": r2_score(y_true, y_pred),
                "mape": mean_absolute_percentage_error(y_true, y_pred),
            },
            problem_type=ProblemType.REGRESSION,
        )

    @staticmethod
    def calculate_binary_metrics(
        y_true: Union[pd.Series, np.ndarray],
        y_pred: Union[pd.Series, np.ndarray],
        pos_label: Optional[Any] = None,
    ) -> MetricsResult:
        """Calculate binary classification metrics.

        Parameters
        ----------
        pos_label : optional
            Label of the positive class. Pass it whenever it is known (the
            validators do): a single fold may contain no positive sample, in
            which case it cannot be recovered from that fold alone. When
            omitted it is inferred as the last entry of the sorted labels seen
            in ``y_true`` and ``y_pred`` together (np.unique sorts ascending),
            which works for {0,1}, {-1,1}, {"no","yes"}, etc.

        Precision, recall and F1 are computed for the positive class against
        everything else, so a stray third label (e.g. a test label that never
        occurred in training) counts as an error instead of raising.
        """
        true_values = np.asarray(y_true)
        pred_values = np.asarray(y_pred)

        if pos_label is None:
            labels = np.unique(np.concatenate([true_values.ravel(), pred_values.ravel()]))
            pos_label = labels[-1] if len(labels) > 0 else 1

        true_positive = true_values == pos_label
        pred_positive = pred_values == pos_label
        return MetricsResult(
            metrics={
                "accuracy": accuracy_score(true_values, pred_values),
                "precision": precision_score(
                    true_positive, pred_positive, pos_label=True, zero_division=0
                ),
                "recall": recall_score(
                    true_positive, pred_positive, pos_label=True, zero_division=0
                ),
                "f1": f1_score(true_positive, pred_positive, pos_label=True, zero_division=0),
            },
            problem_type=ProblemType.BINARY_CLASSIFICATION,
        )

    @staticmethod
    def calculate_multiclass_metrics(
        y_true: Union[pd.Series, np.ndarray], y_pred: Union[pd.Series, np.ndarray]
    ) -> MetricsResult:
        """Calculate classification metrics."""
        return MetricsResult(
            metrics={
                "accuracy": accuracy_score(y_true, y_pred),
                "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
                "recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
                "f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
            },
            problem_type=ProblemType.MULTICLASS_CLASSIFICATION,
        )

    @staticmethod
    def get_primary_metric(problem_type: ProblemType) -> str:
        """Get the primary metric for a problem type."""
        if problem_type in [ProblemType.REGRESSION]:
            return RegressionMetric.MAE.value
        else:
            return ClassificationMetric.F1.value

    @staticmethod
    def get_metric_direction(metric_name: str) -> str:
        """Determine if higher or lower values are better for a metric.

        Accepts full names or abbreviations (e.g. 'Mean Absolute Error' or
        'mae') by normalizing to the abbreviated key first.
        """
        minimize_metrics = {"mae", "mse", "rmse", "mape", "max_error"}

        if MetricsCalculator.to_abbreviation(metric_name) in minimize_metrics:
            return MetricsComplement.MINIMIZE.value
        else:
            return MetricsComplement.MAXIMIZE.value
