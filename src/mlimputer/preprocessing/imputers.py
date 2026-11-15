import numpy as np
import pandas as pd

from typing import Any, Dict, Optional, Literal

from mlimputer.preprocessing.abstract import AbstractEncoder
from mlimputer.utils.logging import logger


class AutoSimpleImputer(AbstractEncoder):
    """Column-wise statistic fill for numeric columns.

    The fill value of every numeric column is learned at ``fit`` time and
    replayed at ``transform`` time. A column that has no observed value at
    fit time (possible when the imputer is fit on a row subset, e.g. with
    block-wise missingness) still gets a finite fill value — ``fill_value``
    when given, otherwise ``0.0`` — so the output never changes shape.
    """

    STRATEGIES = ("mean", "median", "most_frequent", "constant")

    def __init__(
        self,
        strategy: Literal["mean", "median", "most_frequent", "constant"] = "mean",
        fill_value: Optional[float] = None,
    ):
        """
        Initialize AutoSimpleImputer.
        """
        super().__init__()
        if strategy not in self.STRATEGIES:
            raise ValueError(f"strategy must be one of {list(self.STRATEGIES)}; got {strategy!r}")
        self.strategy = strategy
        self.fill_value = fill_value
        self._numeric_columns: Optional[list] = None
        # column -> value used to replace missing entries
        self._fill_values: Dict[str, float] = {}

    def __setstate__(self, state: Dict[str, Any]) -> None:
        # Instances pickled by older releases wrapped a SimpleImputer; recover its stats.
        self.__dict__.update(state)
        if "_fill_values" not in state:
            legacy = state.get("_imputer")
            columns = state.get("_numeric_columns") or []
            stats = getattr(legacy, "statistics_", None)
            self._fill_values = {}
            if stats is not None:
                for col, value in zip(columns, stats):
                    self._fill_values[col] = 0.0 if pd.isna(value) else float(value)

    @property
    def statistics_(self) -> Dict[str, float]:
        """Learned fill value per numeric column."""
        return dict(self._fill_values)

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "AutoSimpleImputer":
        """Fit the simple imputer."""
        super().fit(X, y)

        self._numeric_columns = X.select_dtypes(include=[np.number]).columns.tolist()
        self._fill_values = {}

        if not self._numeric_columns:
            logger.warning("No numeric columns found for imputation")
            return self

        numeric = X[self._numeric_columns]
        if self.strategy == "mean":
            stats = numeric.mean()
        elif self.strategy == "median":
            stats = numeric.median()
        elif self.strategy == "most_frequent":
            # Smallest value among ties, matching scikit-learn's SimpleImputer.
            modes = numeric.mode(dropna=True)
            stats = modes.iloc[0] if len(modes) else pd.Series(np.nan, index=numeric.columns)
        else:  # constant
            constant = 0.0 if self.fill_value is None else self.fill_value
            stats = pd.Series(constant, index=numeric.columns)

        # An all-NaN column has no statistic: fall back to a finite constant.
        fallback = 0.0 if self.fill_value is None else float(self.fill_value)
        empty = [col for col in self._numeric_columns if pd.isna(stats.get(col, np.nan))]
        if empty:
            logger.debug(
                f"{len(empty)} numeric column(s) had no observed value at fit time; "
                f"using {fallback} as their fill value: {empty[:5]}"
            )

        self._fill_values = {
            col: (fallback if col in empty else float(stats[col])) for col in self._numeric_columns
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform with simple imputation."""
        self._validate_fitted()
        X_imputed = X.copy()

        if not self._fill_values:
            # No numeric columns were seen at fit time; nothing to impute.
            return X_imputed

        fill = {}
        for col, value in self._fill_values.items():
            if col not in X_imputed.columns:
                continue
            column = X_imputed[col]
            if not column.isna().any():
                continue
            if not pd.api.types.is_float_dtype(column.dtype):
                # Nullable integers cannot hold a fractional fill value.
                X_imputed[col] = column.astype("float64")
            fill[col] = value

        if fill:
            X_imputed = X_imputed.fillna(value=fill)

        return X_imputed

    def inverse_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Simple imputation is not reversible."""
        logger.warning("SimpleImputer transformation is not reversible")
        return X
