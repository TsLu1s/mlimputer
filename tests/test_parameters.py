import pytest

from mlimputer.schemas.parameters import (
    ImputerParameters,
    imputer_parameters,
    get_model_config,
    update_model_config,
)


class TestImputerParameters:
    def test_factory_returns_all_keys(self):
        params = imputer_parameters()
        expected = ["RandomForest", "ExtraTrees", "GBR", "KNN", "XGBoost", "CatBoost"]
        assert params.keys() == expected

    def test_dict_like_access(self):
        params = imputer_parameters()
        rf = params["RandomForest"]
        assert isinstance(rf, dict)
        assert "n_estimators" in rf

    def test_dict_like_set(self):
        params = imputer_parameters()
        params["RandomForest"] = {"n_estimators": 50}
        assert params["RandomForest"]["n_estimators"] == 50

    def test_get_existing(self):
        params = imputer_parameters()
        knn = params.get("KNN")
        assert isinstance(knn, dict)
        assert "n_neighbors" in knn

    def test_get_missing_returns_default(self):
        params = imputer_parameters()
        result = params.get("NonExistent")
        assert result == {}

    def test_contains(self):
        params = imputer_parameters()
        assert "RandomForest" in params
        assert "CatBoost" in params
        assert "NonExistent" not in params

    def test_catboost_key_is_correct_casing(self):
        params = imputer_parameters()
        cb = params["CatBoost"]
        assert isinstance(cb, dict)
        assert "iterations" in cb

    def test_items(self):
        params = imputer_parameters()
        items = params.items()
        assert len(items) == 6
        names = [k for k, v in items]
        assert "CatBoost" in names

    def test_values(self):
        params = imputer_parameters()
        values = params.values()
        assert len(values) == 6
        assert all(isinstance(v, dict) for v in values)

    def test_update(self):
        params = imputer_parameters()
        params.update({"KNN": {"n_neighbors": 10}})
        assert params["KNN"]["n_neighbors"] == 10

    def test_repr(self):
        params = imputer_parameters()
        assert "ImputerParameters" in repr(params)


class TestGetModelConfig:
    def test_valid_model(self):
        cfg = get_model_config("RandomForest")
        assert isinstance(cfg, dict)
        assert "n_estimators" in cfg

    def test_invalid_model(self):
        with pytest.raises(ValueError, match="Unknown model"):
            get_model_config("FakeModel")


class TestUpdateModelConfig:
    def test_update_valid(self):
        updated = update_model_config("RandomForest", {"n_estimators": 200})
        assert updated["n_estimators"] == 200

    def test_update_invalid_model(self):
        with pytest.raises(ValueError, match="Unknown model"):
            update_model_config("FakeModel", {"n_estimators": 200})

    def test_update_validates(self):
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            update_model_config("RandomForest", {"n_estimators": -1})
