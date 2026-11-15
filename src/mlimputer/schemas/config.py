from pydantic import BaseModel, Field, field_validator, model_validator, ConfigDict
from typing import Dict, Any, Optional, Type, Union

from mlimputer.core.strategy_mapper import StrategyMapper


class BaseConfig(BaseModel):
    """Base configuration model.

    `protected_namespaces=()` is set so subclasses (notably ImputerConfig
    with its `model_configs` field) do not collide with Pydantic v2's
    default `model_*` guard.
    """

    model_config = ConfigDict(
        validate_assignment=True,
        use_enum_values=True,
        arbitrary_types_allowed=True,
        protected_namespaces=(),
    )


class ModelConfig(BaseConfig):
    """Base class for the per-strategy hyperparameter schemas.

    Declared fields are validated; any *additional* key is kept and forwarded
    untouched to the underlying estimator (``extra="allow"``), so every
    estimator option stays reachable (e.g. ``n_jobs``, ``bootstrap``,
    ``tree_method``). A key the estimator does not know is rejected when the
    model is built instead of being dropped silently.
    """

    model_config = ConfigDict(
        validate_assignment=True,
        use_enum_values=True,
        arbitrary_types_allowed=True,
        protected_namespaces=(),
        extra="allow",
    )


def _validate_forest_max_features(v):
    # "auto" was removed for forests in scikit-learn 1.3.
    if isinstance(v, str) and v not in ["sqrt", "log2"]:
        raise ValueError("String max_features must be 'sqrt' or 'log2'")
    return v


class RandomForestConfig(ModelConfig):
    """Configuration for Random Forest imputation."""

    n_estimators: int = Field(default=100, ge=1, le=1000)
    random_state: Optional[int] = Field(default=42)
    criterion: str = Field(default="squared_error")
    max_depth: Optional[int] = Field(default=None, ge=1)
    min_samples_split: int = Field(default=2, ge=2)
    min_samples_leaf: int = Field(default=1, ge=1)
    # None means "use every feature at each split" (scikit-learn semantics).
    max_features: Union[str, int, float, None] = Field(default="sqrt")

    @field_validator("max_features")
    def validate_max_features(cls, v):
        return _validate_forest_max_features(v)


class ExtraTreesConfig(ModelConfig):
    """Configuration for Extra Trees imputation."""

    n_estimators: int = Field(default=100, ge=1, le=1000)
    random_state: Optional[int] = Field(default=42)
    criterion: str = Field(default="squared_error")
    max_depth: Optional[int] = Field(default=None, ge=1)
    min_samples_split: int = Field(default=2, ge=2)
    min_samples_leaf: int = Field(default=1, ge=1)
    max_features: Union[str, int, float, None] = Field(default="sqrt")

    @field_validator("max_features")
    def validate_max_features(cls, v):
        return _validate_forest_max_features(v)


class GradientBoostingConfig(ModelConfig):
    """Configuration for Gradient Boosting imputation."""

    n_estimators: int = Field(default=100, ge=1, le=1000)
    learning_rate: float = Field(default=0.1, gt=0, le=1)
    max_depth: int = Field(default=3, ge=1)
    min_samples_split: int = Field(default=2, ge=2)
    min_samples_leaf: int = Field(default=1, ge=1)
    loss: str = Field(default="squared_error")
    # Seeded by default: unseeded fits are not reproducible.
    random_state: Optional[int] = Field(default=42)


class KNNConfig(ModelConfig):
    """Configuration for KNN imputation."""

    n_neighbors: int = Field(default=5, ge=1)
    weights: str = Field(default="uniform")
    algorithm: str = Field(default="auto")
    leaf_size: int = Field(default=30, ge=1)
    p: int = Field(default=2, ge=1)
    # Standardise features so no single column dominates the distances.
    scale_features: bool = Field(default=True)

    @field_validator("weights")
    def validate_weights(cls, v):
        if v not in ["uniform", "distance"]:
            raise ValueError("weights must be 'uniform' or 'distance'")
        return v

    @field_validator("algorithm")
    def validate_algorithm(cls, v):
        if v not in ["auto", "ball_tree", "kd_tree", "brute"]:
            raise ValueError("Invalid algorithm")
        return v


class XGBoostConfig(ModelConfig):
    """Configuration for XGBoost imputation."""

    n_estimators: int = Field(default=100, ge=1)
    objective: str = Field(default="reg:squarederror")
    learning_rate: float = Field(default=0.1, gt=0, le=1)
    max_depth: int = Field(default=3, ge=1)
    reg_lambda: float = Field(default=1.0, ge=0)
    reg_alpha: float = Field(default=0.0, ge=0)
    subsample: float = Field(default=1.0, gt=0, le=1)
    colsample_bytree: float = Field(default=1.0, gt=0, le=1)
    # 0 is XGBoost's own default seed.
    random_state: Optional[int] = Field(default=0)


class CatBoostConfig(ModelConfig):
    """Configuration for CatBoost imputation."""

    iterations: int = Field(default=100, ge=1)
    loss_function: str = Field(default="RMSE")
    depth: int = Field(default=8, ge=1, le=16)
    learning_rate: float = Field(default=0.1, gt=0)
    l2_leaf_reg: float = Field(default=3.0, ge=0)
    border_count: int = Field(default=254, ge=1)
    subsample: float = Field(default=1.0, gt=0, le=1)
    # 0 is CatBoost's own default seed.
    random_state: Optional[int] = Field(default=0)


# Single source of truth: model name -> hyperparameter schema.
MODEL_CONFIG_REGISTRY: Dict[str, Type[ModelConfig]] = {
    "RandomForest": RandomForestConfig,
    "ExtraTrees": ExtraTreesConfig,
    "GBR": GradientBoostingConfig,
    "KNN": KNNConfig,
    "XGBoost": XGBoostConfig,
    "CatBoost": CatBoostConfig,
}


class ImputerConfig(BaseConfig):
    """Main imputer configuration.

    Only ``model_configs`` is consumed by ``MLimputer`` today (keyed by model
    name, values are the per-strategy config objects). The remaining fields
    are descriptive metadata reserved for future use.
    """

    strategy: str
    model_configs: Dict[
        str,
        Union[
            RandomForestConfig,
            ExtraTreesConfig,
            GradientBoostingConfig,
            KNNConfig,
            XGBoostConfig,
            CatBoostConfig,
        ],
    ] = Field(default_factory=dict)
    preprocessing_config: Optional[Dict[str, Any]] = None
    evaluation_config: Optional[Dict[str, Any]] = None
    parallel_execution: bool = Field(default=False)
    n_jobs: int = Field(default=1, ge=1)
    verbose: int = Field(default=1, ge=0, le=2)
    random_state: Optional[int] = Field(default=42)

    @model_validator(mode="before")
    @classmethod
    def _coerce_model_configs(cls, data):
        """Build each ``model_configs`` entry with the schema its KEY names.

        Plain dicts would otherwise be matched against the Union by shape,
        and since the per-model schemas accept extra keys a KNN dict could be
        read as a RandomForest config. Resolving by key is unambiguous.
        """
        if isinstance(data, dict) and isinstance(data.get("model_configs"), dict):
            coerced = {}
            for name, value in data["model_configs"].items():
                schema = MODEL_CONFIG_REGISTRY.get(StrategyMapper.canonical_name(name) or "")
                if schema is not None and isinstance(value, dict):
                    value = schema(**value)
                coerced[name] = value
            data = {**data, "model_configs": coerced}
        return data
