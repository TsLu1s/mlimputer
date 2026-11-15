import numpy as np
import pandas as pd
from collections.abc import Mapping
from tqdm import tqdm
from datetime import datetime
from typing import Dict, Any, Optional, Union, List

from pydantic import BaseModel

from mlimputer.pipeline.base import AbstractMLImputer, ImputationState
from mlimputer.utils.constants import (
    ImputationStrategy,
    ImputationContext,
    ImputationColumn,
)
from mlimputer.core.strategy_mapper import StrategyMapper
from mlimputer.preprocessing.encoders import AutoLabelEncoder
from mlimputer.preprocessing.imputers import AutoSimpleImputer
from mlimputer.pipeline.factory import ImputerFactory
from mlimputer.schemas.parameters import ImputerParameters, imputer_parameters
from mlimputer.schemas.config import ImputerConfig, MODEL_CONFIG_REGISTRY
from mlimputer.utils.logging import logger
from mlimputer.utils.exceptions import ModelNotFittedError


class _ConstantModel:
    """Stand-in predictor for a target whose observed values are all equal.

    There is nothing to learn from a constant target, and some estimators
    (CatBoost) refuse to train on one, so the constant itself is returned.
    """

    def __init__(self, value: float):
        self.value = float(value)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.value, dtype=np.float64)


class MLimputer(AbstractMLImputer):
    """Optimized ML-based imputation implementation."""

    _CONFIG_MAPPING = MODEL_CONFIG_REGISTRY

    # "constant" is excluded: it needs a fill_value the user would have to set.
    _FEATURE_FILL_STRATEGIES = {"mean", "median", "most_frequent"}

    # Handling of NaN in numeric columns that had no missing values at fit time.
    _UNSEEN_MISSING_POLICIES = {"fill", "ignore", "raise"}

    def __init__(
        self,
        imput_model: str = "RandomForest",
        imputer_configs: Optional[Union[Dict[str, Any], ImputerParameters, ImputerConfig]] = None,
        feature_fill_strategy: str = "mean",
        show_progress: bool = True,
        unseen_missing: str = "fill",
    ):
        """
        Initialize MLimputer.

        Parameters
        ----------
        imput_model : str
            Selected ML algorithm — the imputer that writes every imputed value.
        imputer_configs : dict, ImputerParameters or ImputerConfig, optional
            Per-strategy hyperparameters. Defaults to imputer_parameters().
            Accepted shapes: the object returned by ``imputer_parameters()``,
            a ``{model_name: {hyperparameter: value}}`` dict, or a flat
            ``{hyperparameter: value}`` dict that applies to ``imput_model``.
            Keys beyond the documented ones are forwarded to the underlying
            estimator (e.g. ``n_jobs``); unknown ones raise at construction.
        feature_fill_strategy : {"mean", "median", "most_frequent"}, default "mean"
            Strategy used by the per-column AutoSimpleImputer to fill NaN in
            *other* feature columns so the selected imput_model can train and
            predict. NEVER applied to the target column being imputed.
        show_progress : bool, default True
            Show the per-column tqdm progress bars during fit/transform. Set to
            False to silence them (e.g. when many imputers are fit inside a
            cross-validation loop).
        unseen_missing : {"fill", "ignore", "raise"}, default "fill"
            What ``transform`` does when a numeric column has missing values
            but had none at fit time (no model exists for it):

            * ``"fill"``   — fill with the fit-time ``feature_fill_strategy``
              statistic of that column and log a warning;
            * ``"ignore"`` — leave the NaN in place (behaviour up to 2.1.0);
            * ``"raise"``  — raise ``ValueError``.
        """
        # scikit-learn convention: store constructor arguments untouched.
        self.imput_model = imput_model
        self.imputer_configs = imputer_configs
        self.feature_fill_strategy = feature_fill_strategy
        self.show_progress = show_progress
        self.unseen_missing = unseen_missing

        # Validate eagerly so a bad argument fails here, not at fit time.
        self._resolve_configuration()
        super().__init__(self._strategy)

        self._feature_columns: Optional[List[str]] = None
        self._fallback_values: Dict[str, float] = {}
        self._integer_columns: set = set()

    def __setstate__(self, state: Dict[str, Any]) -> None:
        """Restore a pickled imputer, including ones saved by MLimputer <= 2.1.0."""
        super().__setstate__(state)
        attrs = self.__dict__
        attrs.setdefault("imput_model", attrs.get("_model_name", "RandomForest"))
        attrs.setdefault("imputer_configs", attrs.get("_config"))
        attrs.setdefault("feature_fill_strategy", attrs.get("_feature_fill_strategy", "mean"))
        attrs.setdefault("show_progress", attrs.get("_show_progress", True))
        attrs.setdefault("unseen_missing", "fill")
        attrs.setdefault(
            "_config_key", StrategyMapper.canonical_name(attrs.get("_strategy") or "RandomForest")
        )
        attrs.setdefault("_feature_columns", None)
        attrs.setdefault("_fallback_values", {})
        attrs.setdefault("_integer_columns", set())

    def fit(self, X: pd.DataFrame, y: Any = None) -> "MLimputer":
        """
        Fit imputation models for columns with missing data.

        ``y`` is ignored; it exists so the imputer can be a Pipeline step.
        """
        # Re-read the public parameters so set_params() changes take effect.
        self._resolve_configuration()
        super().fit(X)

        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self._feature_columns = self._select_feature_columns(X)
        self._fallback_values, self._integer_columns = self._compute_fallback_values(X)

        missing_report = self._get_missing_columns(X)
        if missing_report.empty:
            logger.info("No missing values found in numeric columns")
            # Nothing to impute: still a valid fit, and transform() is a no-op.
            self._state = ImputationState(strategy=self._strategy, fit_timestamp=datetime.now())
            self._fitted_configs = {}
            return self

        target_columns = missing_report[ImputationColumn.COLUMN_NAME.value].tolist()

        cat_feature_cols = self._get_categorical_columns(X)
        if cat_feature_cols:
            logger.info(
                f"Encoding {len(cat_feature_cols)} categorical feature column(s) "
                f"across {len(target_columns)} target column(s)"
            )

        fitted_configs = self._fit_all_columns(X, target_columns, missing_report)

        self._state = ImputationState(
            strategy=self._strategy,
            column_order=target_columns,
            fitted_models=fitted_configs,
            fit_timestamp=datetime.now(),
            metadata={"n_columns": len(target_columns)},
        )
        self._fitted_configs = fitted_configs
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform DataFrame by imputing missing values.

        Raises ValueError if any column the imputer was fit on (a fitted
        target or one of its features) is missing from X — silent skips would
        leave NaN cells the user expected to be imputed.
        """
        super().transform(X)
        self._validate_transform_columns(X)

        X_imputed = X.copy()

        # Features are read from the untouched input, as at fit time, so one
        # column's imputed values never feed another column's model.
        for column in tqdm(
            self._state.column_order, desc="Imputing", disable=not self._should_show_progress()
        ):
            if column in self._fitted_configs:
                self._apply_column_imputation(X, X_imputed, column, self._fitted_configs[column])

        self._handle_unseen_missing(X_imputed)

        return X_imputed

    def _resolve_configuration(self) -> None:
        """Derive the validated internal configuration from the public parameters."""
        if self.feature_fill_strategy not in self._FEATURE_FILL_STRATEGIES:
            raise ValueError(
                f"feature_fill_strategy must be one of {sorted(self._FEATURE_FILL_STRATEGIES)}; "
                f"got {self.feature_fill_strategy!r}"
            )
        if self.unseen_missing not in self._UNSEEN_MISSING_POLICIES:
            raise ValueError(
                f"unseen_missing must be one of {sorted(self._UNSEEN_MISSING_POLICIES)}; "
                f"got {self.unseen_missing!r}"
            )

        self._strategy = self._map_strategy(self.imput_model)
        # Canonical name: the key used by every configuration mapping.
        self._config_key = StrategyMapper.to_string(self._strategy)
        # The name as the caller wrote it, kept for reporting.
        self._model_name = (
            self.imput_model
            if isinstance(self.imput_model, str)
            and not isinstance(self.imput_model, ImputationStrategy)
            else self._config_key
        )

        self._config = self._validate_config(self.imput_model, self.imputer_configs)
        self._feature_fill_strategy = self.feature_fill_strategy
        self._show_progress = self.show_progress

        # Build once so rejected hyperparameters fail here rather than mid-fit.
        self._create_model()

    def _map_strategy(self, model_name: str) -> ImputationStrategy:
        """Map model name to strategy enum."""
        try:
            return StrategyMapper.to_enum(model_name)
        except ValueError as e:
            logger.error(f"Invalid strategy: {model_name}")
            raise ValueError(f"Unknown imputation model: {model_name}") from e

    def _validate_config(
        self,
        model_name: str,
        config: Optional[Union[Dict, ImputerParameters, ImputerConfig]],
    ) -> Dict[str, Any]:
        """Validate and normalize configuration.

        Returns a plain ``{canonical_model_name: hyperparameters}`` dict. The
        selected model's hyperparameters are validated eagerly (so a bad
        value fails at construction, not at fit time) whatever shape the
        caller used. The caller's object is never mutated.
        """
        key = StrategyMapper.canonical_name(model_name)
        sections = self._normalize_config_sections(config, key)

        config_class = self._CONFIG_MAPPING.get(key)
        if config_class is not None:
            sections[key] = config_class(**sections.get(key, {})).model_dump()

        return sections

    @staticmethod
    def _normalize_config_sections(config: Any, selected_key: str) -> Dict[str, Dict[str, Any]]:
        """Turn any accepted ``imputer_configs`` shape into ``{model: params}``.

        Model names are canonicalised, so ``{"randomforest": {...}}`` and an
        ``imput_model`` alias such as ``"GradientBoosting"`` find their
        section. A dict with no model-name key at all is read as flat
        hyperparameters for the selected model.
        """
        if config is None:
            return imputer_parameters().to_dict()

        if isinstance(config, ImputerConfig):
            declared = StrategyMapper.canonical_name(config.strategy)
            if declared is not None and declared != selected_key:
                logger.warning(
                    f"ImputerConfig.strategy is '{config.strategy}' but imput_model selects "
                    f"'{selected_key}'; imput_model takes precedence."
                )
            raw = dict(config.model_configs)
        elif isinstance(config, ImputerParameters):
            raw = config.to_dict()
        elif isinstance(config, Mapping):
            raw = dict(config)
        else:
            raise TypeError(
                "imputer_configs must be None, a dict, the object returned by "
                f"imputer_parameters() or an ImputerConfig; got {type(config).__name__}"
            )

        sections: Dict[str, Dict[str, Any]] = {}
        unrecognised = []
        for name, value in raw.items():
            canonical = StrategyMapper.canonical_name(name) if isinstance(name, str) else None
            if canonical is None:
                unrecognised.append(name)
                continue
            if isinstance(value, BaseModel):
                value = value.model_dump()
            if not isinstance(value, Mapping):
                raise TypeError(
                    f"Configuration for '{name}' must be a dict of hyperparameters; "
                    f"got {type(value).__name__}"
                )
            sections[canonical] = dict(value)

        if unrecognised:
            if sections:
                raise ValueError(
                    f"Unrecognised model name(s) in imputer_configs: {unrecognised}. "
                    f"Valid names: {sorted(MODEL_CONFIG_REGISTRY)}"
                )
            # No model-name keys at all: flat hyperparameters for the selected model.
            sections = {selected_key: dict(raw)}

        return sections

    def _select_feature_columns(self, X: pd.DataFrame) -> List[str]:
        """Columns usable as model features: numeric (incl. boolean) and categorical.

        Anything else (datetime, timedelta, ...) cannot be fed to the
        estimators; such columns are left out of the feature matrix and
        returned unchanged by transform().
        """
        categorical = set(self._get_categorical_columns(X))
        usable, skipped = [], []
        for col in X.columns:
            dtype = X[col].dtype
            is_numeric = pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_complex_dtype(
                dtype
            )
            if is_numeric or col in categorical:
                usable.append(col)
            else:
                skipped.append(col)

        if skipped:
            logger.warning(
                f"{len(skipped)} column(s) have a dtype that cannot be used as a model "
                f"feature and are passed through unchanged: "
                f"{[f'{c} ({X[c].dtype})' for c in skipped[:10]]}"
            )
        return usable

    def _compute_fallback_values(self, X: pd.DataFrame) -> tuple:
        """Fit-time statistic of every imputable column, for the unseen-missing fallback."""
        imputable = [c for c in X.columns if self._is_imputable(X[c])]
        if not imputable:
            return {}, set()

        stats = (
            AutoSimpleImputer(strategy=self._feature_fill_strategy).fit(X[imputable]).statistics_
        )
        integer_columns = {c for c in imputable if pd.api.types.is_integer_dtype(X[c].dtype)}
        return stats, integer_columns

    def _validate_transform_columns(self, X: pd.DataFrame) -> None:
        """Every column a fitted model needs must be present at transform time."""
        missing = [c for c in self._state.column_order if c not in X.columns]
        if missing:
            raise ValueError(
                f"Cannot transform: fitted columns missing from input DataFrame: {missing}. "
                f"All columns the imputer was fit on must be present at transform time."
            )

        required = {c for cfg in self._fitted_configs.values() for c in cfg["feature_columns"]}
        missing_features = [c for c in sorted(required, key=str) if c not in X.columns]
        if missing_features:
            raise ValueError(
                f"Cannot transform: feature columns missing from input DataFrame: "
                f"{missing_features}. All columns the imputer was fit on must be present "
                f"at transform time."
            )

    def _fit_all_columns(
        self, X: pd.DataFrame, columns: List[str], missing_report: pd.DataFrame
    ) -> Dict[str, Dict[str, Any]]:
        """Fit imputers for all columns efficiently."""
        fitted = {}

        for idx, column in enumerate(
            tqdm(columns, desc="Fitting", disable=not self._should_show_progress())
        ):
            context = self._create_context(X, column, idx, missing_report)
            fitted[column] = self._create_column_imputer(X, column, context)

        return fitted

    def _create_context(
        self, X: pd.DataFrame, column: str, order: int, report: pd.DataFrame
    ) -> ImputationContext:
        """Create imputation context for a column.

        train_indices are POSITIONAL (numpy where on the null mask values), so
        downstream `X.iloc[train_indices]` is correct regardless of whether the
        caller passed a default RangeIndex or a custom label index.
        """
        col_info = report[report[ImputationColumn.COLUMN_NAME.value] == column].iloc[0]

        null_mask = X[column].isnull().values
        train_positions = np.where(~null_mask)[0].tolist()

        return ImputationContext(
            column_name=column,
            missing_count=int(col_info[ImputationColumn.NULL_COUNT.value]),
            missing_percentage=float(col_info[ImputationColumn.NULL_PERCENTAGE.value]),
            column_dtype=str(X[column].dtype),
            imputation_order=order,
            train_indices=train_positions,
        )

    def _create_column_imputer(
        self, X: pd.DataFrame, column: str, context: ImputationContext
    ) -> Dict[str, Any]:
        """Create and fit imputer for a single column."""
        usable = self._feature_columns
        if usable is None:
            usable = self._select_feature_columns(X)
        feature_cols = [c for c in usable if c != column]
        if not feature_cols:
            raise ValueError(
                f"Cannot impute column '{column}': the DataFrame has no other usable "
                f"(numeric or categorical) column to learn from."
            )

        # Rows where the target is observed.
        train_data = X.iloc[context.train_indices]
        features = train_data[feature_cols]

        encoder = self._setup_encoder(features, column)
        if encoder:
            features = encoder.transform(features)
        features = self._to_float_frame(features)

        # Fill NaN in the feature columns; the target is not part of this frame.
        simple_imputer = AutoSimpleImputer(strategy=self._feature_fill_strategy)
        simple_imputer.fit(features)
        features = simple_imputer.transform(features)

        X_train = features.to_numpy(dtype=np.float64)
        y_train = train_data[column].to_numpy(dtype=np.float64)

        if len(y_train) > 0 and np.all(y_train == y_train[0]):
            logger.debug(f"Column '{column}' is constant where observed; using that value")
            model = _ConstantModel(y_train[0])
        else:
            model = self._create_model()
            model.fit(X_train, y_train)

        return {
            "model": model,
            "encoder": encoder,
            "simple_imputer": simple_imputer,
            "feature_columns": feature_cols,
            "context": context,
        }

    def _apply_column_imputation(
        self,
        X_baseline: pd.DataFrame,
        X_imputed: pd.DataFrame,
        column: str,
        config: Dict[str, Any],
    ) -> None:
        """Apply per-column imputation, writing predictions into X_imputed.

        Features are extracted from the FROZEN baseline (X_baseline), not from
        X_imputed, to keep the transform-time feature distribution aligned with
        what the per-column model saw at fit time. Predictions are written into
        X_imputed in place so the user sees all imputed values in the result.
        """
        # Positional selection works with any index, including duplicate labels.
        null_positions = np.flatnonzero(X_baseline[column].isna().to_numpy())
        if null_positions.size == 0:
            return

        # Replay the fit-time encoder and simple imputer on the baseline rows.
        features = X_baseline.iloc[null_positions][config["feature_columns"]]

        if config["encoder"]:
            features = config["encoder"].transform(features)
        features = self._to_float_frame(features)
        features = config["simple_imputer"].transform(features)

        predictions = config["model"].predict(features.to_numpy(dtype=np.float64))

        self._write_values(X_imputed, column, null_positions, predictions)

    def _handle_unseen_missing(self, X_imputed: pd.DataFrame) -> None:
        """Deal with NaN in numeric columns that have no fitted model.

        A column with no missing value at fit time gets no per-column model,
        so NaN appearing in it later cannot be ML-imputed. Depending on
        ``unseen_missing`` those cells are filled with the column's fit-time
        statistic, left alone, or reported as an error.
        """
        policy = getattr(self, "unseen_missing", "fill")
        if policy == "ignore" or not self._fallback_values:
            return

        unseen = [
            col
            for col in self._fallback_values
            if col not in self._fitted_configs
            and col in X_imputed.columns
            and self._is_imputable(X_imputed[col])
            and X_imputed[col].isna().any()
        ]
        if not unseen:
            return

        if policy == "raise":
            raise ValueError(
                f"Columns {unseen} contain missing values but had none when the imputer "
                f"was fitted, so no imputation model exists for them. Refit on data where "
                f"these columns have missing values, or use unseen_missing='fill'."
            )

        for col in unseen:
            value = self._fallback_values[col]
            if col in self._integer_columns:
                value = float(np.rint(value))
            positions = np.flatnonzero(X_imputed[col].isna().to_numpy())
            self._write_values(X_imputed, col, positions, np.full(positions.size, value))

        logger.warning(
            f"{len(unseen)} column(s) had missing values at transform time but none at fit "
            f"time, so no model was trained for them; filled with the fit-time "
            f"{self._feature_fill_strategy} instead: {unseen[:10]}. Fit on data that "
            f"contains missing values in these columns to get model-based imputation."
        )

    @staticmethod
    def _to_float_frame(df: pd.DataFrame) -> pd.DataFrame:
        """Cast a feature frame to float64 with NaN as the only missing marker.

        Covers plain, nullable (Int64 / Float64 / boolean) and boolean
        columns alike, so every estimator receives an ordinary float matrix.
        """
        try:
            return df.astype(np.float64)
        except (TypeError, ValueError) as e:
            bad = []
            for col in df.columns:
                try:
                    df[col].astype(np.float64)
                except (TypeError, ValueError):
                    bad.append(f"{col} ({df[col].dtype})")
            raise ValueError(
                f"Could not convert feature column(s) to numbers: {bad}. Column dtypes "
                f"must be consistent between fit and transform."
            ) from e

    @staticmethod
    def _write_values(
        frame: pd.DataFrame, column: str, positions: np.ndarray, values: np.ndarray
    ) -> None:
        """Write values into ``frame[column]`` at row positions, keeping its dtype.

        Model output is float64. Integer columns (nullable ``Int64`` etc.)
        receive the rounded value and narrower floats (``float32``) the
        down-cast one, so the column dtype is preserved instead of pandas
        rejecting the assignment.
        """
        values = np.asarray(values, dtype=np.float64).ravel()
        dtype = frame[column].dtype
        numpy_dtype = getattr(dtype, "numpy_dtype", dtype)

        if pd.api.types.is_integer_dtype(dtype):
            bounds = np.iinfo(numpy_dtype)
            values = np.clip(np.rint(values), bounds.min, bounds.max).astype(numpy_dtype)
        elif pd.api.types.is_float_dtype(dtype):
            values = values.astype(numpy_dtype)

        frame.iloc[positions, frame.columns.get_loc(column)] = values

    def _setup_encoder(
        self, data: pd.DataFrame, target_column: Optional[str] = None
    ) -> Optional[AutoLabelEncoder]:
        """Setup encoder for categorical columns if needed."""
        cat_cols = self._get_categorical_columns(data, exclude=target_column)

        if not cat_cols:
            return None

        encoder = AutoLabelEncoder()
        encoder.fit(data[cat_cols])
        return encoder

    def _create_model(self) -> Any:
        """Create imputation model instance."""
        model_config = self._config.get(self._config_key, {})
        return ImputerFactory.create(self._strategy, model_config)

    def _should_show_progress(self) -> bool:
        """Determine if progress bar should be shown."""
        # Read the public parameter so set_params() applies without a refit.
        return bool(getattr(self, "show_progress", self._show_progress))

    def get_state(self) -> ImputationState:
        """Get current imputation state."""
        if not self.is_fitted:
            raise ModelNotFittedError("Imputer not fitted")
        return self._state

    def set_state(self, state: ImputationState) -> None:
        """Restore imputation state."""
        self._state = state
        self._fitted_configs = state.fitted_models
        if state.strategy != self._strategy:
            # Keep the reported model consistent with the restored strategy.
            self._strategy = state.strategy
            self._config_key = StrategyMapper.to_string(state.strategy)
            self._model_name = self._config_key
            self.imput_model = self._config_key

    def get_summary(self) -> Dict[str, Any]:
        """Get imputation summary."""
        if not self.is_fitted:
            return {"status": "not_fitted"}

        return {
            "status": "fitted",
            "strategy": self._strategy.value,
            "n_columns_imputed": len(self._state.column_order),
            "columns": self._state.column_order,
            "fit_timestamp": self._state.fit_timestamp.isoformat(),
            "model": self._model_name,
            "feature_fill_strategy": self._feature_fill_strategy,
            "unseen_missing": getattr(self, "unseen_missing", "fill"),
        }
