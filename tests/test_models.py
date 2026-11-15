import numpy as np
import pytest

from mlimputer.models.tree_based import (
    RandomForestImputation,
    ExtraTreesImputation,
    GBRImputation,
)
from mlimputer.models.neighbors import KNNImputation
from mlimputer.models.boosting import XGBoostImputation, CatBoostImputation


@pytest.fixture
def train_data():
    np.random.seed(42)
    X = np.random.randn(100, 5)
    y = X @ np.array([1, 2, 3, 4, 5]) + np.random.randn(100) * 0.1
    return X, y


class TestRandomForestImputation:
    def test_fit_predict(self, train_data):
        X, y = train_data
        model = RandomForestImputation(n_estimators=10, random_state=42)
        model.fit(X, y)
        preds = model.predict(X[:5])
        assert preds.shape == (5,)

    def test_not_fitted_raises(self, train_data):
        model = RandomForestImputation(n_estimators=10)
        with pytest.raises(RuntimeError, match="not fitted"):
            model.predict(train_data[0])

    def test_get_params(self):
        model = RandomForestImputation(n_estimators=50, random_state=0)
        params = model.get_params()
        assert params["n_estimators"] == 50
        assert params["random_state"] == 0

    def test_set_params_resets_fitted(self, train_data):
        X, y = train_data
        model = RandomForestImputation(n_estimators=10, random_state=42)
        model.fit(X, y)
        assert model._is_fitted is True
        model.set_params(n_estimators=20)
        assert model._is_fitted is False

    def test_wrong_feature_count(self, train_data):
        X, y = train_data
        model = RandomForestImputation(n_estimators=10, random_state=42)
        model.fit(X, y)
        with pytest.raises(ValueError, match="Expected 5 features"):
            model.predict(np.random.randn(3, 7))


class TestExtraTreesImputation:
    def test_fit_predict(self, train_data):
        X, y = train_data
        model = ExtraTreesImputation(n_estimators=10, random_state=42)
        model.fit(X, y)
        preds = model.predict(X[:5])
        assert preds.shape == (5,)


class TestGBRImputation:
    def test_fit_predict(self, train_data):
        X, y = train_data
        model = GBRImputation(n_estimators=10, learning_rate=0.1)
        model.fit(X, y)
        preds = model.predict(X[:5])
        assert preds.shape == (5,)


class TestKNNImputation:
    def test_fit_predict(self, train_data):
        X, y = train_data
        model = KNNImputation(n_neighbors=3)
        model.fit(X, y)
        preds = model.predict(X[:5])
        assert preds.shape == (5,)


class TestXGBoostImputation:
    def test_fit_predict(self, train_data):
        X, y = train_data
        model = XGBoostImputation(n_estimators=10, max_depth=3)
        model.fit(X, y)
        preds = model.predict(X[:5])
        assert preds.shape == (5,)


class TestCatBoostImputation:
    def test_fit_predict(self, train_data):
        X, y = train_data
        model = CatBoostImputation(iterations=10, depth=3)
        model.fit(X, y)
        preds = model.predict(X[:5])
        assert preds.shape == (5,)
