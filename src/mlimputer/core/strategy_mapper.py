from typing import Optional, Union
from mlimputer.utils.constants import ImputationStrategy


class StrategyMapper:
    """Handles conversion between user-friendly strings and ImputationStrategy enums."""

    STRING_TO_ENUM = {
        "RandomForest": ImputationStrategy.RANDOM_FOREST,
        "ExtraTrees": ImputationStrategy.EXTRA_TREES,
        "GBR": ImputationStrategy.GBR,
        "KNN": ImputationStrategy.KNN,
        "XGBoost": ImputationStrategy.XGBOOST,
        "CatBoost": ImputationStrategy.CATBOOST,
        # Legacy spellings kept for backward compatibility
        "Catboost": ImputationStrategy.CATBOOST,
        "RANDOM_FOREST": ImputationStrategy.RANDOM_FOREST,
        "EXTRA_TREES": ImputationStrategy.EXTRA_TREES,
        "XGBOOST": ImputationStrategy.XGBOOST,
        "CATBOOST": ImputationStrategy.CATBOOST,
        "randomforest": ImputationStrategy.RANDOM_FOREST,
        "extratrees": ImputationStrategy.EXTRA_TREES,
        "gbr": ImputationStrategy.GBR,
        "knn": ImputationStrategy.KNN,
        "xgboost": ImputationStrategy.XGBOOST,
        "catboost": ImputationStrategy.CATBOOST,
    }

    @classmethod
    def to_enum(cls, strategy: Union[ImputationStrategy, str]) -> ImputationStrategy:
        if isinstance(strategy, ImputationStrategy):
            return strategy

        if isinstance(strategy, str):
            try:
                return ImputationStrategy(strategy)
            except ValueError:
                pass

            if strategy in cls.STRING_TO_ENUM:
                return cls.STRING_TO_ENUM[strategy]

            strategy_lower = strategy.lower()
            if strategy_lower in cls.STRING_TO_ENUM:
                return cls.STRING_TO_ENUM[strategy_lower]

        available = list(set(cls.STRING_TO_ENUM.keys()))
        raise ValueError(
            f"Unknown strategy: '{strategy}'. " f"Available options: {sorted(available)}"
        )

    # Canonical name per strategy: the key used by every configuration mapping.
    ENUM_TO_STRING = {
        ImputationStrategy.RANDOM_FOREST: "RandomForest",
        ImputationStrategy.EXTRA_TREES: "ExtraTrees",
        ImputationStrategy.GBR: "GBR",
        ImputationStrategy.KNN: "KNN",
        ImputationStrategy.XGBOOST: "XGBoost",
        ImputationStrategy.CATBOOST: "CatBoost",
    }

    @classmethod
    def to_string(cls, strategy: ImputationStrategy) -> str:
        """Return the canonical user-facing name of a strategy."""
        return cls.ENUM_TO_STRING.get(strategy, strategy.value)

    @classmethod
    def canonical_name(cls, strategy: Union[ImputationStrategy, str]) -> Optional[str]:
        """Resolve any accepted spelling to its canonical name, or None.

        ``"randomforest"``, ``"RANDOM_FOREST"`` and ``"RandomForest"`` all map
        to ``"RandomForest"``; an unknown name returns ``None`` instead of
        raising, which makes it usable for "is this a model name?" checks.
        """
        try:
            return cls.to_string(cls.to_enum(strategy))
        except ValueError:
            return None
