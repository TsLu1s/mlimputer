import xgboost as xgb
from catboost import CatBoostRegressor

from mlimputer.core.base import BaseImputationModel


class XGBoostImputation(BaseImputationModel):
    """XGBoost imputation model."""

    # Native-API spellings XGBoost accepts in place of the scikit-learn names.
    _NATIVE_ALIASES = {"eta", "lambda", "alpha", "seed", "nthread"}

    def __init__(
        self,
        n_estimators: int = 100,
        objective: str = "reg:squarederror",
        learning_rate: float = 0.1,
        max_depth: int = 3,
        reg_lambda: float = 1,
        reg_alpha: float = 0,
        subsample: float = 1,
        colsample_bytree: float = 1,
        **kwargs,
    ):
        # XGBoost silently ignores unknown options, so reject them here.
        known = set(xgb.XGBRegressor().get_params()) | self._NATIVE_ALIASES
        unknown = sorted(set(kwargs) - known)
        if unknown:
            raise TypeError(f"Unknown XGBoost parameter(s): {unknown}")

        super().__init__(
            n_estimators=n_estimators,
            objective=objective,
            learning_rate=learning_rate,
            max_depth=max_depth,
            reg_lambda=reg_lambda,
            reg_alpha=reg_alpha,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            **kwargs,
        )
        self._initialize_model()

    def _initialize_model(self) -> None:
        """Initialize XGBoost model."""
        params = self.model_params.copy()
        params.setdefault("verbosity", 0)
        self.model = xgb.XGBRegressor(**params)


class CatBoostImputation(BaseImputationModel):
    """CatBoost imputation model."""

    # CatBoost accepts at most one of these.
    _VERBOSITY_KEYS = ("verbose", "silent", "logging_level", "verbose_eval")

    def __init__(
        self,
        iterations: int = 100,
        loss_function: str = "RMSE",
        depth: int = 8,
        learning_rate: float = 0.1,
        l2_leaf_reg: float = 3,
        border_count: int = 254,
        subsample: float = 1,
        **kwargs,
    ):
        super().__init__(
            iterations=iterations,
            loss_function=loss_function,
            depth=depth,
            learning_rate=learning_rate,
            l2_leaf_reg=l2_leaf_reg,
            border_count=border_count,
            subsample=subsample,
            **kwargs,
        )
        self._initialize_model()

    def _initialize_model(self) -> None:
        """Initialize CatBoost model."""
        params = self.model_params.copy()
        params.setdefault("save_snapshot", False)
        # Stops CatBoost writing catboost_info/ into the working directory.
        params.setdefault("allow_writing_files", False)
        if not any(key in params for key in self._VERBOSITY_KEYS):
            params["verbose"] = False
        # `random_seed` and `random_state` are synonyms and mutually exclusive.
        if "random_seed" in params:
            params.pop("random_state", None)
        self.model = CatBoostRegressor(**params)
