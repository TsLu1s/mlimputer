import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator

from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any

from mlimputer.utils.constants import (
    ProblemType,
    MetricsComplement,
    BaseValidationConfig,
    EvaluationResult,
)
from mlimputer.evaluation.metrics import MetricsCalculator
from mlimputer.utils.logging import logger


def unique_model_names(models: List[BaseEstimator]) -> List[str]:
    """Display name per model, unique within the list.

    The class name is used as-is when it occurs once. Several models of the
    same class (e.g. two RandomForests with different depths) get a numeric
    suffix - ``RandomForestRegressor_1``, ``RandomForestRegressor_2`` - so
    their results stay on separate leaderboard rows instead of being merged.
    """
    totals: Dict[str, int] = {}
    for model in models:
        name = model.__class__.__name__
        totals[name] = totals.get(name, 0) + 1

    seen: Dict[str, int] = {}
    names = []
    for model in models:
        name = model.__class__.__name__
        if totals[name] == 1:
            names.append(name)
        else:
            seen[name] = seen.get(name, 0) + 1
            names.append(f"{name}_{seen[name]}")
    return names


class AbstractValidator(ABC):
    """Abstract base class for all validators."""

    def __init__(self, config: Optional[BaseValidationConfig] = None):
        """Initialize validator."""
        self.config = config or BaseValidationConfig()
        self.results: List[EvaluationResult] = []
        self.leaderboard: Optional[pd.DataFrame] = None
        self._problem_type: Optional[ProblemType] = None
        self._is_validated: bool = False

    @abstractmethod
    def validate(self, X: pd.DataFrame, target: str, models: List[BaseEstimator], **kwargs) -> Any:
        """Validate models."""
        pass

    @abstractmethod
    def _create_splits(self, X: pd.DataFrame, y: pd.Series, **kwargs) -> List[tuple]:
        """Create validation splits."""
        pass

    @abstractmethod
    def _evaluate_model(
        self,
        model: BaseEstimator,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        fold: Optional[int] = None,
    ) -> EvaluationResult:
        """Evaluate a single model."""
        pass

    def get_leaderboard(self) -> pd.DataFrame:
        """Get validation leaderboard."""
        if self.leaderboard is None:
            raise ValueError("No results available. Run validation first.")
        return self.leaderboard.copy()

    def _detect_problem_type(self, y: pd.Series) -> ProblemType:
        """Detect problem type from target variable (shared detector)."""
        from mlimputer.evaluation.detection import detect_problem_type

        return detect_problem_type(y)

    def _validate_inputs(self, X, target, models, y=None):
        """Validate inputs for evaluation."""
        if X is None or X.empty:
            raise ValueError("Input DataFrame is empty")

        if y is None and target not in X.columns:
            raise ValueError(f"Target column '{target}' not found in DataFrame")

        if not models:
            raise ValueError("No models provided for validation")

    def _calculate_mean_metrics(self, results: List[EvaluationResult]) -> Dict[str, float]:
        """Calculate mean metrics across results."""
        if not results:
            return {}

        metrics_dict = {}
        all_keys = set()
        for r in results:
            all_keys.update(r.metrics.keys())

        for key in all_keys:
            values = [r.metrics.get(key, np.nan) for r in results]
            values = [v for v in values if not np.isnan(v)]
            metrics_dict[key] = np.mean(values) if values else 0.0

        return metrics_dict

    def _calculate_std_metrics(self, results: List[EvaluationResult]) -> Dict[str, float]:
        """Calculate standard deviation of metrics across results."""
        if not results:
            return {}

        metrics_dict = {}
        all_keys = set()
        for r in results:
            all_keys.update(r.metrics.keys())

        for key in all_keys:
            values = [r.metrics.get(key, np.nan) for r in results]
            values = [v for v in values if not np.isnan(v)]
            metrics_dict[key] = np.std(values) if values else 0.0

        return metrics_dict

    def _get_best_fold(self, results: List[EvaluationResult]) -> int:
        """Get the fold number with best performance."""
        return self._get_extreme_fold(results, get_best=True)

    def _get_worst_fold(self, results: List[EvaluationResult]) -> int:
        """Get the fold number with worst performance."""
        return self._get_extreme_fold(results, get_best=False)

    def _get_extreme_fold(self, results: List[EvaluationResult], get_best: bool = True) -> int:
        """
        Get the fold number with best or worst performance.
        """
        if not results:
            return 0

        primary_metric = MetricsCalculator.get_primary_metric(self._problem_type)
        direction = MetricsCalculator.get_metric_direction(primary_metric)

        abbreviated_metric = MetricsCalculator.to_abbreviation(primary_metric)

        default_value = float("inf") if direction == MetricsComplement.MINIMIZE.value else 0
        values = [r.metrics.get(abbreviated_metric, default_value) for r in results]

        is_minimize = direction == MetricsComplement.MINIMIZE.value

        # The best of a minimised metric, or the worst of a maximised one, is its minimum.
        want_minimum = get_best == is_minimize

        extreme_idx = np.argmin(values) if want_minimum else np.argmax(values)

        return results[extreme_idx].fold if results[extreme_idx].fold else 0

    def reset(self) -> None:
        """Reset validator state."""
        self.results = []
        self.leaderboard = None
        self._problem_type = None
        self._is_validated = False
        logger.debug("Validator state reset")
