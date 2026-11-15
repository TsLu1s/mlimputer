from typing import Dict, Any, Optional
from dataclasses import dataclass
from mlimputer.schemas.config import MODEL_CONFIG_REGISTRY


@dataclass
class ImputerParameters:
    """Container for all imputer parameters with dict-like interface."""

    RandomForest: Dict[str, Any]
    ExtraTrees: Dict[str, Any]
    GBR: Dict[str, Any]
    KNN: Dict[str, Any]
    XGBoost: Dict[str, Any]
    CatBoost: Dict[str, Any]

    def __getitem__(self, key: str) -> Dict[str, Any]:
        """Allow dict-like access."""
        return getattr(self, key)

    def __setitem__(self, key: str, value: Dict[str, Any]) -> None:
        """Allow dict-like setting."""
        setattr(self, key, value)

    def get(self, key: str, default: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Configuration dictionary or default
        """
        try:
            return self[key]
        except (AttributeError, KeyError):
            return default if default is not None else {}

    def keys(self):
        """Get available model keys."""
        return ["RandomForest", "ExtraTrees", "GBR", "KNN", "XGBoost", "CatBoost"]

    def values(self):
        """Get all configuration values."""
        return [getattr(self, key) for key in self.keys()]

    def items(self):
        """Get all key-value pairs."""
        return [(key, getattr(self, key)) for key in self.keys()]

    def update(self, other: Dict[str, Dict[str, Any]]) -> None:
        """Update multiple configurations at once."""
        for key, value in other.items():
            if hasattr(self, key):
                setattr(self, key, value)

    def to_dict(self) -> Dict[str, Dict[str, Any]]:
        """Return a plain ``{model_name: hyperparameters}`` dict (copies)."""
        return {key: dict(value) for key, value in self.items()}

    def __contains__(self, key: str) -> bool:
        """Check if a model configuration exists."""
        return key in self.keys()

    def __repr__(self) -> str:
        """String representation."""
        return f"ImputerParameters(models={self.keys()})"


def imputer_parameters() -> ImputerParameters:
    """
    Get default imputation parameters with validation.
    """
    return ImputerParameters(
        **{name: schema().model_dump() for name, schema in MODEL_CONFIG_REGISTRY.items()}
    )


def get_model_config(model_name: str) -> Dict[str, Any]:
    """
    Get configuration for a specific model.
    """
    params = imputer_parameters()
    if model_name not in params.keys():
        raise ValueError(f"Unknown model: {model_name}")
    return params[model_name]


def update_model_config(model_name: str, updates: Dict[str, Any]) -> Dict[str, Any]:
    """
    Update model configuration with validation.
    """
    config_class = MODEL_CONFIG_REGISTRY.get(model_name)
    if not config_class:
        raise ValueError(f"Unknown model: {model_name}")

    current = get_model_config(model_name)
    current.update(updates)

    validated = config_class(**current)
    return validated.model_dump()
