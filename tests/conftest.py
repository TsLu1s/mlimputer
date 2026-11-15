import numpy as np
import pandas as pd
import pytest

from mlimputer.data.data_generator import ImputationDatasetGenerator


@pytest.fixture
def generator():
    return ImputationDatasetGenerator(random_state=42)


@pytest.fixture
def regression_data(generator):
    """Small regression dataset with missing values."""
    X, y = generator.quick_regression(n_samples=200, n_features=5, missing_rate=0.15)
    return X, y


@pytest.fixture
def regression_data_no_missing():
    """Regression dataset without missing values."""
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(100, 5), columns=[f"num_{i}" for i in range(5)])
    y = pd.Series(np.random.randn(100), name="target")
    return X, y


@pytest.fixture
def binary_data(generator):
    """Small binary classification dataset with missing values."""
    X, y = generator.quick_binary(n_samples=200, n_features=5, missing_rate=0.15)
    return X, y


@pytest.fixture
def multiclass_data(generator):
    """Small multiclass classification dataset with missing values."""
    X, y = generator.quick_multiclass(n_samples=200, n_features=5, n_classes=3, missing_rate=0.15)
    return X, y


@pytest.fixture
def mixed_data():
    """Dataset with both numeric and categorical columns, some missing."""
    np.random.seed(42)
    n = 100
    X = pd.DataFrame(
        {
            "num_0": np.random.randn(n),
            "num_1": np.random.randn(n),
            "num_2": np.random.randn(n),
            "cat_0": np.random.choice(["a", "b", "c"], n),
            "cat_1": np.random.choice(["x", "y"], n),
        }
    )
    for col in ["num_0", "num_1", "num_2"]:
        mask = np.random.random(n) < 0.15
        X.loc[mask, col] = np.nan
    y = pd.Series(np.random.randn(n), name="target")
    return X, y
