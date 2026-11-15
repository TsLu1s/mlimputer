import numpy as np
import pandas as pd
import pytest

from mlimputer.data.data_generator import ImputationDatasetGenerator


class TestGeneratorRegression:
    def test_generates_correct_shape(self, generator):
        X, y = generator.generate(n_samples=100, n_features=10, task="regression")
        assert X.shape == (100, 10)
        assert len(y) == 100

    def test_has_missing_values(self, generator):
        X, y = generator.generate(n_samples=200, n_features=5, missing_rate=0.2)
        assert X.isna().sum().sum() > 0

    def test_target_is_numeric(self, generator):
        X, y = generator.generate(n_samples=100, n_features=5, task="regression")
        assert y.dtype in [np.float64, np.float32]

    def test_no_missing_rate_zero(self, generator):
        X, y = generator.generate(n_samples=100, n_features=5, missing_rate=0.0)
        assert X.isna().sum().sum() == 0


class TestGeneratorClassification:
    def test_binary(self, generator):
        X, y = generator.generate(
            n_samples=200, n_features=5, task="binary_classification"
        )
        assert y.nunique() == 2

    def test_multiclass(self, generator):
        X, y = generator.generate(
            n_samples=300, n_features=5, task="multiclass_classification", n_classes=4
        )
        assert y.nunique() >= 3

    def test_classification_target_is_object(self, generator):
        X, y = generator.generate(
            n_samples=100, n_features=5, task="binary_classification"
        )
        assert y.dtype == "object"


class TestGeneratorCategorical:
    def test_adds_categorical_columns(self, generator):
        X, y = generator.generate(
            n_samples=100, n_features=5, n_categorical=3, missing_rate=0.1
        )
        cat_cols = X.select_dtypes(include=["object", "string"]).columns
        assert len(cat_cols) == 3

    def test_categorical_column_names(self, generator):
        X, y = generator.generate(
            n_samples=100, n_features=5, n_categorical=2, missing_rate=0.1
        )
        assert "cat_0" in X.columns
        assert "cat_1" in X.columns


class TestGeneratorMissingPatterns:
    def test_random_pattern(self, generator):
        X, y = generator.generate(
            n_samples=200, n_features=5, missing_pattern="random", missing_rate=0.2
        )
        assert X.isna().sum().sum() > 0

    def test_columnwise_pattern(self, generator):
        X, y = generator.generate(
            n_samples=200, n_features=5, missing_pattern="column_wise", missing_rate=0.2
        )
        assert X.isna().sum().sum() > 0

    def test_correlated_pattern(self, generator):
        X, y = generator.generate(
            n_samples=200, n_features=5, missing_pattern="correlated", missing_rate=0.2
        )
        assert X.isna().sum().sum() > 0

    def test_invalid_pattern_raises(self, generator):
        with pytest.raises(ValueError, match="Unknown missing pattern"):
            generator.generate(
                n_samples=100, n_features=5, missing_pattern="invalid"
            )


class TestGeneratorValidation:
    def test_too_few_samples_raises(self, generator):
        with pytest.raises(ValueError, match="n_samples must be >= 10"):
            generator.generate(n_samples=5, n_features=5)

    def test_too_few_features_raises(self, generator):
        with pytest.raises(ValueError, match="n_features must be >= 2"):
            generator.generate(n_samples=100, n_features=1)

    def test_invalid_task_raises(self, generator):
        with pytest.raises(ValueError, match="Unknown task"):
            generator.generate(n_samples=100, n_features=5, task="invalid")


class TestQuickMethods:
    def test_quick_regression(self, generator):
        X, y = generator.quick_regression(n_samples=100)
        assert X.shape[0] == 100
        assert X.isna().sum().sum() > 0

    def test_quick_binary(self, generator):
        X, y = generator.quick_binary(n_samples=100)
        assert y.nunique() == 2

    def test_quick_multiclass(self, generator):
        X, y = generator.quick_multiclass(n_samples=150, n_classes=4)
        assert y.nunique() >= 3


class TestCreateBenchmark:
    def test_benchmark_keys(self, generator):
        benchmark = generator.create_benchmark()
        assert "small_reg" in benchmark
        assert "medium_reg" in benchmark
        assert "small_binary" in benchmark
        assert "small_multi" in benchmark
        assert "correlated_reg" in benchmark
        assert "columnwise_multi" in benchmark

    def test_benchmark_values_are_tuples(self, generator):
        benchmark = generator.create_benchmark()
        for key, (X, y) in benchmark.items():
            assert isinstance(X, pd.DataFrame)
            assert isinstance(y, pd.Series)
