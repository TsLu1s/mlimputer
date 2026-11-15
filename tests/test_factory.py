import pytest

from mlimputer.pipeline.factory import ImputerFactory
from mlimputer.utils.constants import ImputationStrategy
from mlimputer.core.base import BaseImputationModel
from mlimputer.utils.exceptions import ConfigurationError


class TestImputerFactory:
    def test_create_all_strategies(self):
        for strategy in ImputationStrategy:
            model = ImputerFactory.create(strategy)
            assert isinstance(model, BaseImputationModel)

    def test_create_by_string(self):
        model = ImputerFactory.create("RandomForest")
        assert isinstance(model, BaseImputationModel)

    def test_create_catboost_canonical(self):
        model = ImputerFactory.create("CatBoost")
        assert isinstance(model, BaseImputationModel)

    def test_create_catboost_legacy(self):
        model = ImputerFactory.create("Catboost")
        assert isinstance(model, BaseImputationModel)

    def test_create_with_config(self):
        model = ImputerFactory.create("RandomForest", {"n_estimators": 50, "random_state": 0})
        params = model.get_params()
        assert params["n_estimators"] == 50

    def test_create_invalid_strategy(self):
        with pytest.raises(ConfigurationError):
            ImputerFactory.create("NonExistentModel")

    def test_get_available_strategies(self):
        available = ImputerFactory.get_available_strategies()
        assert isinstance(available, list)
        assert len(available) == 6
        assert "RandomForest" in available
        assert "CatBoost" in available

    def test_create_with_invalid_config_raises(self):
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            ImputerFactory.create("KNN", {"weights": "invalid_value"})
