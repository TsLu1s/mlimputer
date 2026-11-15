import numpy as np
import pandas as pd
import pytest

from mlimputer.utils.splitter import DataSplitter, adjusted_train_test_split


@pytest.fixture
def sample_data():
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(100, 3), columns=["a", "b", "c"])
    y = pd.Series(np.random.randn(100), name="target")
    return X, y


class TestDataSplitter:
    def test_train_test_split(self, sample_data):
        X, y = sample_data
        splitter = DataSplitter(random_state=42)
        X_train, X_test, y_train, y_test = splitter.split(X, y, test_size=0.2)
        assert len(X_train) == 80
        assert len(X_test) == 20
        assert len(y_train) == 80
        assert len(y_test) == 20

    def test_indices_are_reset(self, sample_data):
        X, y = sample_data
        splitter = DataSplitter()
        X_train, X_test, y_train, y_test = splitter.split(X, y, test_size=0.2)
        assert X_train.index[0] == 0
        assert X_test.index[0] == 0

    def test_train_val_test_split(self, sample_data):
        X, y = sample_data
        splitter = DataSplitter()
        results = splitter.split(X, y, test_size=0.2, val_size=0.2)
        X_train, X_val, X_test, y_train, y_val, y_test = results
        assert len(X_test) == 20
        total = len(X_train) + len(X_val) + len(X_test)
        assert total == 100

    def test_train_val_test_split_single_array(self, sample_data):
        X, _ = sample_data
        splitter = DataSplitter()
        results = splitter.split(X, test_size=0.2, val_size=0.2)
        X_train, X_val, X_test = results
        assert len(X_test) == 20
        total = len(X_train) + len(X_val) + len(X_test)
        assert total == 100

    def test_quick_split(self, sample_data):
        X, y = sample_data
        splitter = DataSplitter()
        X_train, X_test, y_train, y_test = splitter.quick_split(X, y, test_size=0.3)
        assert len(X_train) + len(X_test) == 100

    def test_quick_split_no_y(self, sample_data):
        X, _ = sample_data
        splitter = DataSplitter()
        X_train, X_test = splitter.quick_split(X, test_size=0.3)
        assert len(X_train) + len(X_test) == 100

    def test_reproducibility(self, sample_data):
        X, y = sample_data
        s1 = DataSplitter(random_state=42)
        s2 = DataSplitter(random_state=42)
        r1 = s1.split(X, y, test_size=0.2)
        r2 = s2.split(X, y, test_size=0.2)
        pd.testing.assert_frame_equal(r1[0], r2[0])


class TestAdjustedTrainTestSplit:
    def test_backward_compat(self, sample_data):
        X, y = sample_data
        results = adjusted_train_test_split(X, y, test_size=0.25, random_state=42)
        assert len(results) == 4
        assert len(results[0]) + len(results[1]) == 100
