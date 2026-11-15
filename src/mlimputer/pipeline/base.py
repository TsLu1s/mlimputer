import numpy as np
import pandas as pd

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, Set

from sklearn.base import BaseEstimator, TransformerMixin

from mlimputer.utils.constants import (
    ImputationColumn,
    ImputationStrategy,
    ImputationContext,
    ImputationState,
)
from mlimputer.utils.exceptions import ModelNotFittedError


class AbstractMLImputer(TransformerMixin, BaseEstimator, ABC):
    """Abstract base class for MLimputer imputation pipeline.

    Inherits the scikit-learn estimator protocol (``get_params`` /
    ``set_params`` / ``clone`` support, ``fit(X, y=None)`` signature), so
    concrete imputers can be used as a step in ``sklearn.pipeline.Pipeline``.
    Subclasses must store every constructor argument on ``self`` under the
    same name, unmodified.
    """

    CATEGORICAL_DTYPES: Set[str] = {"object", "category", "string"}

    def __init__(self, strategy: ImputationStrategy):
        """
        Initialize abstract imputer.
        """
        self._strategy = strategy
        self._state: Optional[ImputationState] = None
        self._fitted_configs: Dict[str, Dict[str, Any]] = {}

    @property
    def is_fitted(self) -> bool:
        """Check if imputer is fitted."""
        return self._state is not None and self._state.is_fitted

    def __sklearn_is_fitted__(self) -> bool:
        """Hook used by ``sklearn.utils.validation.check_is_fitted``."""
        return self.is_fitted

    def __sklearn_tags__(self):
        """Declare that missing values in X are expected (scikit-learn >= 1.6)."""
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags

    def _more_tags(self) -> Dict[str, Any]:
        """Same declaration for scikit-learn < 1.6."""
        return {"allow_nan": True}

    @property
    def strategy(self) -> ImputationStrategy:
        """Get imputation strategy."""
        return self._strategy

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: Any = None) -> "AbstractMLImputer":
        """
        Fit the imputer on data. ``y`` is accepted for scikit-learn
        compatibility and ignored.
        """
        self._validate_fit_data(X)
        return self

    @abstractmethod
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data by imputing missing values.
        """
        self._validate_transform_data(X)
        return X

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params) -> pd.DataFrame:
        """Fit and transform in one step."""
        return self.fit(X, y, **fit_params).transform(X)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Output column names: imputation never adds, drops or renames columns."""
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if not self.is_fitted:
            raise ModelNotFittedError(
                f"{self.__class__.__name__} must be fitted before get_feature_names_out"
            )
        return np.asarray(getattr(self, "feature_names_in_", []), dtype=object)

    def _validate_frame(self, X: Any) -> None:
        """Checks shared by fit and transform: container type and column labels."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                f"{self.__class__.__name__} expects a pandas DataFrame, got "
                f"{type(X).__name__}. Wrap array data with pd.DataFrame(...) first."
            )
        if not X.columns.is_unique:
            duplicated = X.columns[X.columns.duplicated()].unique().tolist()
            raise ValueError(
                f"DataFrame has duplicate column names {duplicated}; column names must be unique."
            )

    def _validate_fit_data(self, X: pd.DataFrame) -> None:
        """Validate data for fitting."""
        self._validate_frame(X)
        if X.empty:
            raise ValueError("Cannot fit on empty DataFrame")
        if X.isna().all().any():
            cols = X.columns[X.isna().all()].tolist()
            raise ValueError(f"Columns {cols} contain only missing values")

    def _validate_transform_data(self, X: pd.DataFrame) -> None:
        """Validate data for transformation."""
        if not self.is_fitted:
            raise ModelNotFittedError(f"{self.__class__.__name__} must be fitted before transform")
        self._validate_frame(X)
        if X.empty:
            raise ValueError("Cannot transform empty DataFrame")

    @staticmethod
    def _is_imputable(series: pd.Series) -> bool:
        """True for numeric columns that can be an imputation target.

        Booleans are numeric for pandas but a regressor's output is not a
        valid boolean, so they are used as features only.
        """
        dtype = series.dtype
        return (
            pd.api.types.is_numeric_dtype(dtype)
            and not pd.api.types.is_bool_dtype(dtype)
            and not pd.api.types.is_complex_dtype(dtype)
        )

    def _get_missing_columns(self, X: pd.DataFrame) -> pd.DataFrame:
        """Get numeric columns with missing values, sorted by null fraction."""
        num_cols = [c for c in X.columns if self._is_imputable(X[c])]

        missing_info = []
        for col in num_cols:
            null_count = int(X[col].isna().sum())
            if null_count > 0:
                missing_info.append(
                    {
                        ImputationColumn.COLUMN_NAME.value: col,
                        ImputationColumn.NULL_COUNT.value: null_count,
                        ImputationColumn.NULL_PERCENTAGE.value: null_count / len(X),
                    }
                )

        if not missing_info:
            return pd.DataFrame()

        return (
            pd.DataFrame(missing_info)
            .sort_values(ImputationColumn.NULL_PERCENTAGE.value)
            .reset_index(drop=True)
        )

    def _get_categorical_columns(
        self, df: pd.DataFrame, exclude: Optional[str] = None
    ) -> List[str]:
        """Get categorical columns, optionally excluding one."""
        cols = df.select_dtypes(include=self.CATEGORICAL_DTYPES).columns.tolist()
        return [c for c in cols if c != exclude] if exclude else cols

    @abstractmethod
    def _create_column_imputer(
        self, X: pd.DataFrame, column: str, context: ImputationContext
    ) -> Dict[str, Any]:
        """Create imputer configuration for a single column."""
        pass

    @abstractmethod
    def _apply_column_imputation(
        self,
        X_baseline: pd.DataFrame,
        X_imputed: pd.DataFrame,
        column: str,
        config: Dict[str, Any],
    ) -> None:
        """Apply imputation for a single column.

        Reads features from the frozen X_baseline (matching the fit-time view)
        and writes predictions into X_imputed in place.
        """
        pass
