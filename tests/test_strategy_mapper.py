import pytest

from mlimputer.core.strategy_mapper import StrategyMapper
from mlimputer.utils.constants import ImputationStrategy


class TestStrategyMapperToEnum:
    def test_canonical_names(self):
        assert StrategyMapper.to_enum("RandomForest") == ImputationStrategy.RANDOM_FOREST
        assert StrategyMapper.to_enum("ExtraTrees") == ImputationStrategy.EXTRA_TREES
        assert StrategyMapper.to_enum("GBR") == ImputationStrategy.GBR
        assert StrategyMapper.to_enum("KNN") == ImputationStrategy.KNN
        assert StrategyMapper.to_enum("XGBoost") == ImputationStrategy.XGBOOST
        assert StrategyMapper.to_enum("CatBoost") == ImputationStrategy.CATBOOST

    def test_legacy_catboost_casing(self):
        assert StrategyMapper.to_enum("Catboost") == ImputationStrategy.CATBOOST

    def test_lowercase(self):
        assert StrategyMapper.to_enum("randomforest") == ImputationStrategy.RANDOM_FOREST
        assert StrategyMapper.to_enum("knn") == ImputationStrategy.KNN
        assert StrategyMapper.to_enum("catboost") == ImputationStrategy.CATBOOST

    def test_uppercase_enum_names(self):
        assert StrategyMapper.to_enum("RANDOM_FOREST") == ImputationStrategy.RANDOM_FOREST
        assert StrategyMapper.to_enum("CATBOOST") == ImputationStrategy.CATBOOST

    def test_passthrough_enum(self):
        for strategy in ImputationStrategy:
            assert StrategyMapper.to_enum(strategy) is strategy

    def test_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown strategy"):
            StrategyMapper.to_enum("NonExistent")

    def test_enum_value_strings(self):
        # The enum values themselves (e.g. "RandomForest", "CatBoost") should resolve
        for strategy in ImputationStrategy:
            assert StrategyMapper.to_enum(strategy.value) == strategy


class TestStrategyMapperToString:
    def test_all_strategies(self):
        assert StrategyMapper.to_string(ImputationStrategy.RANDOM_FOREST) == "RandomForest"
        assert StrategyMapper.to_string(ImputationStrategy.EXTRA_TREES) == "ExtraTrees"
        assert StrategyMapper.to_string(ImputationStrategy.GBR) == "GBR"
        assert StrategyMapper.to_string(ImputationStrategy.KNN) == "KNN"
        assert StrategyMapper.to_string(ImputationStrategy.XGBOOST) == "XGBoost"
        assert StrategyMapper.to_string(ImputationStrategy.CATBOOST) == "CatBoost"

    def test_roundtrip(self):
        for strategy in ImputationStrategy:
            name = StrategyMapper.to_string(strategy)
            assert StrategyMapper.to_enum(name) == strategy
