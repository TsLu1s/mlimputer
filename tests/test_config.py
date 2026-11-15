import pytest
from pydantic import ValidationError

from mlimputer.schemas.config import (
    RandomForestConfig,
    ExtraTreesConfig,
    GradientBoostingConfig,
    KNNConfig,
    XGBoostConfig,
    CatBoostConfig,
    ImputerConfig,
)


class TestRandomForestConfig:
    def test_defaults(self):
        cfg = RandomForestConfig()
        assert cfg.n_estimators == 100
        assert cfg.random_state == 42
        assert cfg.criterion == "squared_error"
        assert cfg.max_depth is None
        assert cfg.max_features == "sqrt"

    def test_custom(self):
        cfg = RandomForestConfig(n_estimators=50, max_depth=10, max_features="log2")
        assert cfg.n_estimators == 50
        assert cfg.max_depth == 10
        assert cfg.max_features == "log2"

    def test_invalid_n_estimators(self):
        with pytest.raises(ValidationError):
            RandomForestConfig(n_estimators=0)
        with pytest.raises(ValidationError):
            RandomForestConfig(n_estimators=1001)

    def test_invalid_max_features_string(self):
        with pytest.raises(ValidationError):
            RandomForestConfig(max_features="invalid")

    def test_numeric_max_features(self):
        cfg = RandomForestConfig(max_features=0.5)
        assert cfg.max_features == 0.5
        cfg = RandomForestConfig(max_features=3)
        assert cfg.max_features == 3

    def test_model_dump(self):
        cfg = RandomForestConfig()
        d = cfg.model_dump()
        assert isinstance(d, dict)
        assert "n_estimators" in d
        assert "random_state" in d


class TestExtraTreesConfig:
    def test_defaults(self):
        cfg = ExtraTreesConfig()
        assert cfg.n_estimators == 100
        assert cfg.max_features == "sqrt"

    def test_invalid_min_samples_split(self):
        with pytest.raises(ValidationError):
            ExtraTreesConfig(min_samples_split=1)


class TestGradientBoostingConfig:
    def test_defaults(self):
        cfg = GradientBoostingConfig()
        assert cfg.learning_rate == 0.1
        assert cfg.max_depth == 3
        assert cfg.loss == "squared_error"

    def test_invalid_learning_rate(self):
        with pytest.raises(ValidationError):
            GradientBoostingConfig(learning_rate=0)
        with pytest.raises(ValidationError):
            GradientBoostingConfig(learning_rate=1.5)


class TestKNNConfig:
    def test_defaults(self):
        cfg = KNNConfig()
        assert cfg.n_neighbors == 5
        assert cfg.weights == "uniform"
        assert cfg.algorithm == "auto"

    def test_invalid_weights(self):
        with pytest.raises(ValidationError):
            KNNConfig(weights="invalid")

    def test_invalid_algorithm(self):
        with pytest.raises(ValidationError):
            KNNConfig(algorithm="invalid")

    def test_valid_weights(self):
        cfg = KNNConfig(weights="distance")
        assert cfg.weights == "distance"

    def test_valid_algorithms(self):
        for algo in ["auto", "ball_tree", "kd_tree", "brute"]:
            cfg = KNNConfig(algorithm=algo)
            assert cfg.algorithm == algo


class TestXGBoostConfig:
    def test_defaults(self):
        cfg = XGBoostConfig()
        assert cfg.n_estimators == 100
        assert cfg.objective == "reg:squarederror"
        assert cfg.learning_rate == 0.1
        assert cfg.subsample == 1.0

    def test_invalid_subsample(self):
        with pytest.raises(ValidationError):
            XGBoostConfig(subsample=0)
        with pytest.raises(ValidationError):
            XGBoostConfig(subsample=1.5)


class TestCatBoostConfig:
    def test_defaults(self):
        cfg = CatBoostConfig()
        assert cfg.iterations == 100
        assert cfg.loss_function == "RMSE"
        assert cfg.depth == 8
        assert cfg.learning_rate == 0.1

    def test_invalid_depth(self):
        with pytest.raises(ValidationError):
            CatBoostConfig(depth=0)
        with pytest.raises(ValidationError):
            CatBoostConfig(depth=17)


class TestImputerConfig:
    def test_defaults(self):
        cfg = ImputerConfig(strategy="RandomForest")
        assert cfg.strategy == "RandomForest"
        assert cfg.model_configs == {}
        assert cfg.parallel_execution is False
        assert cfg.random_state == 42
