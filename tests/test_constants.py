import pytest
from datetime import datetime

from mlimputer.utils.constants import (
    ImputationStrategy,
    ImputerStrategy,
    ProblemType,
    FoldStrategy,
    ValidationStrategy,
    ImputationContext,
    ImputationState,
    CrossValidationConfig,
    EvaluationResult,
)


class TestImputationStrategy:
    def test_enum_values(self):
        assert ImputationStrategy.RANDOM_FOREST.value == "RandomForest"
        assert ImputationStrategy.EXTRA_TREES.value == "ExtraTrees"
        assert ImputationStrategy.GBR.value == "GradientBoosting"
        assert ImputationStrategy.KNN.value == "KNN"
        assert ImputationStrategy.XGBOOST.value == "XGBoost"
        assert ImputationStrategy.CATBOOST.value == "CatBoost"

    def test_all_strategies_are_strings(self):
        for strategy in ImputationStrategy:
            assert isinstance(strategy.value, str)

    def test_construct_from_value(self):
        assert ImputationStrategy("RandomForest") is ImputationStrategy.RANDOM_FOREST
        assert ImputationStrategy("CatBoost") is ImputationStrategy.CATBOOST


class TestProblemType:
    def test_enum_values(self):
        assert ProblemType.REGRESSION.value == "regression"
        assert ProblemType.BINARY_CLASSIFICATION.value == "binary_classification"
        assert ProblemType.MULTICLASS_CLASSIFICATION.value == "multiclass_classification"


class TestImputerStrategy:
    def test_simple_strategies(self):
        assert ImputerStrategy.MEAN.value == "mean"
        assert ImputerStrategy.MEDIAN.value == "median"
        assert ImputerStrategy.MODE.value == "most_frequent"
        assert ImputerStrategy.CONSTANT.value == "constant"


class TestImputationContext:
    def test_creation(self):
        ctx = ImputationContext(
            column_name="col_a",
            missing_count=10,
            missing_percentage=0.1,
            column_dtype="float64",
            imputation_order=0,
            train_indices=[0, 1, 2],
        )
        assert ctx.column_name == "col_a"
        assert ctx.missing_count == 10
        assert ctx.missing_percentage == 0.1
        assert ctx.train_indices == [0, 1, 2]
        assert ctx.metadata == {}

    def test_metadata_default(self):
        ctx = ImputationContext(
            column_name="x",
            missing_count=0,
            missing_percentage=0.0,
            column_dtype="int64",
            imputation_order=0,
            train_indices=[],
        )
        assert ctx.metadata == {}

    def test_train_indices_are_positional(self):
        # Positional indices, so a custom DataFrame index cannot misalign rows.
        ctx = ImputationContext(
            column_name="col_a",
            missing_count=2,
            missing_percentage=0.4,
            column_dtype="float64",
            imputation_order=0,
            train_indices=[0, 2, 4],
        )
        assert all(isinstance(i, int) for i in ctx.train_indices)


class TestImputationState:
    def test_empty_state_is_not_fitted(self):
        state = ImputationState(strategy=ImputationStrategy.RANDOM_FOREST)
        assert state.is_fitted is False
        assert state.column_order == []
        assert state.fitted_models == {}

    def test_fitted_state(self):
        state = ImputationState(
            strategy=ImputationStrategy.KNN,
            fitted_models={"col_a": {"model": "dummy"}},
            column_order=["col_a"],
            fit_timestamp=datetime.now(),
        )
        assert state.is_fitted is True


class TestCrossValidationConfig:
    def test_defaults(self):
        config = CrossValidationConfig()
        assert config.n_splits == 5
        assert config.shuffle is True
        assert config.random_state == 42
        # AUTO: stratified folds for classification, K-fold for regression
        assert config.fold_strategy == FoldStrategy.AUTO
        assert config.strategy == ValidationStrategy.CROSS_VALIDATION

    def test_custom_values(self):
        config = CrossValidationConfig(n_splits=10, shuffle=False, random_state=0)
        assert config.n_splits == 10
        assert config.shuffle is False
        assert config.random_state == 0


class TestEvaluationResult:
    def test_creation(self):
        result = EvaluationResult(
            model_name="TestModel",
            metrics={"mae": 0.5, "rmse": 0.8},
            fold=1,
            train_samples=80,
            validation_samples=20,
            training_time=0.1,
            prediction_time=0.01,
        )
        assert result.model_name == "TestModel"
        assert result.metrics["mae"] == 0.5
        assert result.fold == 1
        assert result.timestamp is not None
