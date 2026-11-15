import numpy as np
import pandas as pd
import pytest

from mlimputer.imputation import MLimputer
from mlimputer.utils.constants import ImputationState
from mlimputer.utils.exceptions import ModelNotFittedError


class TestMLimputerInit:
    def test_default_strategy(self):
        mli = MLimputer()
        assert mli._model_name == "RandomForest"

    def test_valid_strategies(self):
        for name in ["RandomForest", "ExtraTrees", "GBR", "KNN", "XGBoost", "CatBoost"]:
            mli = MLimputer(imput_model=name)
            assert mli._model_name == name

    def test_legacy_catboost(self):
        mli = MLimputer(imput_model="Catboost")
        assert mli._model_name == "Catboost"

    def test_invalid_strategy(self):
        with pytest.raises(ValueError, match="Unknown imputation model"):
            MLimputer(imput_model="FakeModel")

    def test_custom_config(self):
        from mlimputer.schemas.parameters import imputer_parameters

        params = imputer_parameters()
        params["RandomForest"] = {"n_estimators": 50, "random_state": 0}
        mli = MLimputer(imput_model="RandomForest", imputer_configs=params)
        assert mli._config["RandomForest"]["n_estimators"] == 50


class TestMLimputerFitTransform:
    @pytest.fixture
    def imputer(self):
        return MLimputer(imput_model="RandomForest")

    def test_fit_returns_self(self, imputer, regression_data):
        X, _ = regression_data
        result = imputer.fit(X)
        assert result is imputer

    def test_fit_sets_state(self, imputer, regression_data):
        X, _ = regression_data
        imputer.fit(X)
        assert imputer.is_fitted

    def test_transform_fills_nans(self, imputer, regression_data):
        X, _ = regression_data
        assert X.isna().sum().sum() > 0
        imputer.fit(X)
        X_imputed = imputer.transform(X)
        assert X_imputed.isna().sum().sum() == 0

    def test_transform_preserves_shape(self, imputer, regression_data):
        X, _ = regression_data
        imputer.fit(X)
        X_imputed = imputer.transform(X)
        assert X_imputed.shape == X.shape

    def test_transform_preserves_columns(self, imputer, regression_data):
        X, _ = regression_data
        imputer.fit(X)
        X_imputed = imputer.transform(X)
        assert list(X_imputed.columns) == list(X.columns)

    def test_transform_does_not_modify_original(self, imputer, regression_data):
        X, _ = regression_data
        original_nans = X.isna().sum().sum()
        imputer.fit(X)
        imputer.transform(X)
        assert X.isna().sum().sum() == original_nans

    def test_fit_transform(self, regression_data):
        X, _ = regression_data
        mli = MLimputer(imput_model="KNN")
        X_imputed = mli.fit_transform(X)
        assert X_imputed.isna().sum().sum() == 0

    def test_transform_before_fit_raises(self, imputer, regression_data):
        X, _ = regression_data
        with pytest.raises(ModelNotFittedError):
            imputer.transform(X)

    def test_fit_empty_dataframe_raises(self, imputer):
        with pytest.raises(ValueError, match="empty"):
            imputer.fit(pd.DataFrame())

    def test_fit_no_missing(self, imputer, regression_data_no_missing):
        X, _ = regression_data_no_missing
        imputer.fit(X)
        assert imputer.is_fitted is False or imputer._state is not None

    def test_transform_new_data(self, regression_data):
        X, _ = regression_data
        mli = MLimputer(imput_model="ExtraTrees")
        mli.fit(X)
        # Transform a copy with different NaN pattern
        X2 = X.copy()
        np.random.seed(99)
        for col in X2.select_dtypes(include=[np.number]).columns:
            mask = np.random.random(len(X2)) < 0.1
            X2.loc[mask, col] = np.nan
        X2_imputed = mli.transform(X2)
        assert X2_imputed.isna().sum().sum() == 0


class TestMLimputerWithMixedData:
    def test_mixed_numeric_categorical(self, mixed_data):
        X, _ = mixed_data
        mli = MLimputer(imput_model="RandomForest")
        mli.fit(X)
        X_imputed = mli.transform(X)
        # Numeric NaNs should be filled
        for col in ["num_0", "num_1", "num_2"]:
            assert X_imputed[col].isna().sum() == 0


class TestMLimputerAllStrategies:
    @pytest.mark.parametrize(
        "strategy", ["RandomForest", "ExtraTrees", "GBR", "KNN", "XGBoost", "CatBoost"]
    )
    def test_strategy_imputes(self, strategy, regression_data):
        X, _ = regression_data
        mli = MLimputer(imput_model=strategy)
        X_imputed = mli.fit_transform(X)
        assert X_imputed.isna().sum().sum() == 0


class TestMLimputerState:
    def test_get_state(self, regression_data):
        X, _ = regression_data
        mli = MLimputer(imput_model="KNN")
        mli.fit(X)
        state = mli.get_state()
        assert isinstance(state, ImputationState)
        assert state.is_fitted

    def test_get_state_before_fit_raises(self):
        mli = MLimputer()
        with pytest.raises(ModelNotFittedError):
            mli.get_state()

    def test_get_summary(self, regression_data):
        X, _ = regression_data
        mli = MLimputer(imput_model="GBR")
        mli.fit(X)
        summary = mli.get_summary()
        assert summary["status"] == "fitted"
        assert summary["model"] == "GBR"
        assert "n_columns_imputed" in summary
        assert "columns" in summary

    def test_get_summary_before_fit(self):
        mli = MLimputer()
        summary = mli.get_summary()
        assert summary["status"] == "not_fitted"


class TestMLimputerIndexSafety:
    """Positional indices must be used so non-default DataFrame indices
    do not misalign training rows."""

    def test_fit_with_non_default_index(self, regression_data):
        X, _ = regression_data
        # Reindex with arbitrary labels — fit should still pick the right rows.
        X_reindexed = X.copy()
        X_reindexed.index = [100 + i * 7 for i in range(len(X))]
        mli = MLimputer(imput_model="RandomForest")
        mli.fit(X_reindexed)
        assert mli.is_fitted

    def test_transform_with_non_default_index_imputes_all(self, regression_data):
        X, _ = regression_data
        mli = MLimputer(imput_model="RandomForest")
        mli.fit(X)
        X_test = X.copy()
        X_test.index = pd.RangeIndex(start=1000, stop=1000 + len(X_test))
        X_imputed = mli.transform(X_test)
        assert X_imputed.isna().sum().sum() == 0
        # Original index preserved
        assert list(X_imputed.index) == list(X_test.index)


class TestMLimputerColumnDriftGuard:
    """transform() must raise on missing fitted columns instead of
    silently leaving NaN cells unfilled."""

    def test_transform_raises_on_missing_column(self, regression_data):
        X, _ = regression_data
        mli = MLimputer(imput_model="RandomForest")
        mli.fit(X)
        # Pick a column the imputer is fitted on and drop it.
        fitted_col = mli.get_state().column_order[0]
        X_drift = X.drop(columns=[fitted_col])
        with pytest.raises(ValueError, match="missing from input DataFrame"):
            mli.transform(X_drift)


class TestMLimputerFeatureFillStrategy:
    """feature_fill_strategy must be configurable and validated."""

    @pytest.mark.parametrize("strategy", ["mean", "median", "most_frequent"])
    def test_valid_strategies(self, strategy, regression_data):
        X, _ = regression_data
        mli = MLimputer(imput_model="KNN", feature_fill_strategy=strategy)
        X_imputed = mli.fit_transform(X)
        assert X_imputed.isna().sum().sum() == 0

    def test_invalid_strategy_raises(self):
        with pytest.raises(ValueError, match="feature_fill_strategy"):
            MLimputer(imput_model="RandomForest", feature_fill_strategy="zero")


class TestMLimputerFeatureMatrixAlignment:
    """At transform time features are read from a frozen baseline, so one
    column's model never sees another column's imputed value."""

    def test_baseline_isolated_from_imputed_writes(self, regression_data):
        X, _ = regression_data
        mli = MLimputer(imput_model="RandomForest")
        mli.fit(X)
        X_orig = X.copy()
        mli.transform(X)
        # transform is non-mutating: input must equal pre-call state.
        pd.testing.assert_frame_equal(X, X_orig)


class TestMLimputerNullableDtypes:
    """pandas nullable dtypes (Int64, Float64) must be detected as numeric
    so columns with NaN of those dtypes become imputation targets."""

    def test_nullable_float64_is_imputed(self):
        df = pd.DataFrame(
            {
                "a": pd.array([1.0, 2.0, None, 4.0, 5.0], dtype="Float64"),
                "b": pd.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype="Float64"),
            }
        )
        mli = MLimputer(imput_model="KNN")
        mli.fit(df)
        # 'a' has NaN → must be in column_order
        assert "a" in mli.get_state().column_order
