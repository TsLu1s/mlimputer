"""Regression tests for the imputation core: configuration handling,
missingness patterns, dtypes, input validation, reproducibility,
scikit-learn interoperability and side effects.

Each class pins one behaviour that used to crash, be silently wrong, or leak
outside the package.
"""

import logging
import pickle

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from mlimputer import ImputationStrategy, ImputerConfig, MLimputer, imputer_parameters
from mlimputer.data.data_generator import ImputationDatasetGenerator
from mlimputer.preprocessing.encoders import AutoLabelEncoder
from mlimputer.preprocessing.imputers import AutoSimpleImputer
from mlimputer.schemas.config import KNNConfig, RandomForestConfig
from mlimputer.utils.exceptions import ConfigurationError


@pytest.fixture
def frame():
    """200 x 4 numeric frame with ~20% NaN in columns a and b; c and d complete."""
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(200, 4), columns=list("abcd"))
    X.loc[rng.rand(200) < 0.2, "a"] = np.nan
    X.loc[rng.rand(200) < 0.2, "b"] = np.nan
    return X


def quiet(**kwargs):
    return MLimputer(show_progress=False, **kwargs)


def first_model(imputer):
    return next(iter(imputer._fitted_configs.values()))["model"]


class TestConfigResolution:
    """Hyperparameters must reach the estimator whatever shape or spelling
    the caller used — or fail loudly. They must never be dropped silently."""

    @pytest.mark.parametrize(
        "alias, section, key",
        [
            ("randomforest", "RandomForest", "n_estimators"),
            ("RANDOM_FOREST", "RandomForest", "n_estimators"),
            ("GradientBoosting", "GBR", "n_estimators"),
            ("gbr", "GBR", "n_estimators"),
            ("Catboost", "CatBoost", "iterations"),
        ],
    )
    def test_alias_names_keep_hyperparameters(self, frame, alias, section, key):
        params = imputer_parameters()
        params[section][key] = 7
        imputer = quiet(imput_model=alias, imputer_configs=params).fit(frame)
        assert first_model(imputer).model_params[key] == 7

    def test_enum_model_name_keeps_hyperparameters(self, frame):
        params = imputer_parameters()
        params["GBR"]["n_estimators"] = 9
        imputer = quiet(imput_model=ImputationStrategy.GBR, imputer_configs=params).fit(frame)
        assert first_model(imputer).model_params["n_estimators"] == 9
        assert imputer.get_summary()["model"] == "GBR"

    def test_extra_estimator_parameters_are_forwarded(self, frame):
        params = imputer_parameters()
        params["RandomForest"]["n_jobs"] = 2
        imputer = quiet(imput_model="RandomForest", imputer_configs=params).fit(frame)
        assert first_model(imputer).model.n_jobs == 2

    @pytest.mark.parametrize(
        "model, bad",
        [("RandomForest", "n_estimatorz"), ("XGBoost", "max_dpth"), ("CatBoost", "iteratons")],
    )
    def test_misspelled_hyperparameter_fails_at_construction(self, model, bad):
        with pytest.raises(ConfigurationError):
            quiet(imput_model=model, imputer_configs={model: {bad: 3}})

    def test_invalid_value_fails_at_construction(self):
        with pytest.raises(ValidationError):
            quiet(imput_model="RandomForest", imputer_configs={"RandomForest": {"n_estimators": 0}})

    def test_flat_dict_applies_to_selected_model(self, frame):
        imputer = quiet(imput_model="RandomForest", imputer_configs={"n_estimators": 7}).fit(frame)
        assert first_model(imputer).model_params["n_estimators"] == 7

    def test_nested_dict_with_alias_key(self, frame):
        imputer = quiet(
            imput_model="RandomForest", imputer_configs={"randomforest": {"n_estimators": 7}}
        ).fit(frame)
        assert first_model(imputer).model_params["n_estimators"] == 7

    def test_unknown_model_key_next_to_valid_ones_raises(self):
        with pytest.raises(ValueError, match="Unrecognised model name"):
            quiet(imputer_configs={"RandomForest": {}, "RandomForrest": {"n_estimators": 5}})

    def test_wrong_config_type_raises(self):
        with pytest.raises(TypeError, match="imputer_configs"):
            quiet(imputer_configs=[("n_estimators", 5)])

    def test_imputer_config_with_model_objects(self, frame):
        cfg = ImputerConfig(
            strategy="RandomForest",
            model_configs={"RandomForest": RandomForestConfig(n_estimators=9)},
        )
        imputer = quiet(imput_model="RandomForest", imputer_configs=cfg).fit(frame)
        assert first_model(imputer).model_params["n_estimators"] == 9

    def test_imputer_config_dict_values_resolved_by_key(self):
        cfg = ImputerConfig(strategy="KNN", model_configs={"KNN": {"n_neighbors": 3}})
        assert isinstance(cfg.model_configs["KNN"], KNNConfig)
        assert cfg.model_configs["KNN"].n_neighbors == 3

    def test_callers_parameters_are_not_mutated(self, frame):
        params = imputer_parameters()
        before = params.to_dict()
        quiet(imput_model="KNN", imputer_configs=params).fit(frame)
        assert params.to_dict() == before

    def test_xgboost_native_alias_is_accepted(self, frame):
        imputer = quiet(imput_model="XGBoost", imputer_configs={"XGBoost": {"nthread": 1}})
        imputer.fit(frame)
        assert first_model(imputer).model_params["nthread"] == 1

    def test_parameters_contains_only_model_names(self):
        params = imputer_parameters()
        assert "KNN" in params
        assert "keys" not in params  # method names are not model sections


class TestMissingnessPatterns:
    def test_block_wise_missingness(self):
        """A feature with no observed value among the target's training rows
        used to make the feature fill drop a column and crash fit."""
        rng = np.random.RandomState(1)
        X = pd.DataFrame({"a": rng.randn(100), "b": rng.randn(100), "c": rng.randn(100)})
        X.loc[:49, "a"] = np.nan
        X.loc[50:, "b"] = np.nan
        out = quiet(imput_model="RandomForest").fit_transform(X)
        assert out.isna().sum().sum() == 0
        assert out.shape == X.shape

    @pytest.mark.parametrize("model", ["CatBoost", "GBR", "KNN"])
    def test_constant_observed_target(self, frame, model):
        frame["k"] = 3.0
        frame.loc[[0, 1], "k"] = np.nan
        out = quiet(imput_model=model).fit_transform(frame)
        assert out.loc[[0, 1], "k"].tolist() == [3.0, 3.0]

    def test_knn_with_fewer_rows_than_neighbors(self):
        X = pd.DataFrame(
            {"a": [1.0, 2.0, np.nan, np.nan, np.nan, np.nan], "b": [1.0, 2, 3, 4, 5, 6]}
        )
        out = quiet(imput_model="KNN").fit_transform(X)
        assert out.isna().sum().sum() == 0

    def test_single_usable_column_raises_clearly(self):
        with pytest.raises(ValueError, match="no other usable"):
            quiet(imput_model="KNN").fit(pd.DataFrame({"a": [1.0, np.nan, 3.0]}))


class TestUnseenMissing:
    """NaN in a numeric column that was complete at fit time."""

    @pytest.fixture
    def split(self, frame):
        test = frame.iloc[:40].copy().reset_index(drop=True)
        test.loc[[0, 1, 2], "c"] = np.nan
        return frame, test

    def test_default_fills_with_fit_statistic(self, split, caplog):
        train, test = split
        with caplog.at_level(logging.WARNING):
            out = quiet(imput_model="KNN").fit(train).transform(test)
        assert out["c"].isna().sum() == 0
        assert out.loc[0, "c"] == pytest.approx(train["c"].mean())
        assert any("none at fit time" in rec.message for rec in caplog.records)

    def test_median_strategy_is_used_for_the_fallback(self, split):
        train, test = split
        out = quiet(imput_model="KNN", feature_fill_strategy="median").fit(train).transform(test)
        assert out.loc[0, "c"] == pytest.approx(train["c"].median())

    def test_ignore_keeps_previous_behaviour(self, split):
        train, test = split
        out = quiet(imput_model="KNN", unseen_missing="ignore").fit(train).transform(test)
        assert out["c"].isna().sum() == 3

    def test_raise_policy(self, split):
        train, test = split
        imputer = quiet(imput_model="KNN", unseen_missing="raise").fit(train)
        with pytest.raises(ValueError, match="had none when the imputer was fitted"):
            imputer.transform(test)

    def test_invalid_policy_rejected(self):
        with pytest.raises(ValueError, match="unseen_missing"):
            MLimputer(unseen_missing="drop")

    def test_integer_column_gets_integer_fallback(self, frame):
        frame["count"] = np.arange(len(frame)) % 7
        test = frame.iloc[:10].copy()
        test["count"] = test["count"].astype(float)
        test.iloc[0, test.columns.get_loc("count")] = np.nan
        out = quiet(imput_model="KNN").fit(frame).transform(test)
        assert float(out["count"].iloc[0]).is_integer()

    def test_applies_when_fit_data_had_no_missing_values(self, frame):
        complete = frame.fillna(0.0)
        test = complete.iloc[:5].copy()
        test.iloc[0, 0] = np.nan
        out = quiet(imput_model="KNN").fit(complete).transform(test)
        assert out.isna().sum().sum() == 0


class TestInputValidation:
    def test_numpy_input_raises_type_error(self, frame):
        with pytest.raises(TypeError, match="pandas DataFrame"):
            quiet().fit(frame.to_numpy())

    def test_duplicate_column_names_raise(self, frame):
        frame.columns = ["a", "a", "c", "d"]
        with pytest.raises(ValueError, match="duplicate column names"):
            quiet().fit(frame)

    def test_missing_feature_column_at_transform(self, frame):
        imputer = quiet(imput_model="KNN").fit(frame)
        with pytest.raises(ValueError, match="missing from input DataFrame"):
            imputer.transform(frame.drop(columns=["d"]))

    def test_extra_column_at_transform_is_passed_through(self, frame):
        imputer = quiet(imput_model="KNN").fit(frame)
        wider = frame.assign(extra="x")
        out = imputer.transform(wider)
        assert out["extra"].tolist() == ["x"] * len(frame)
        assert out[["a", "b"]].isna().sum().sum() == 0

    def test_integer_column_labels(self):
        rng = np.random.RandomState(4)
        X = pd.DataFrame(rng.randn(80, 3))  # columns are 0, 1, 2
        X.iloc[::7, 0] = np.nan
        test = X.copy()
        test.iloc[1, 2] = np.nan  # complete at fit -> unseen-missing path
        out = quiet(imput_model="KNN").fit(X).transform(test)
        assert out.isna().sum().sum() == 0
        assert list(out.columns) == [0, 1, 2]

    def test_column_order_at_transform_does_not_matter(self, frame):
        imputer = quiet(imput_model="KNN").fit(frame)
        expected = imputer.transform(frame)
        shuffled = imputer.transform(frame[["d", "b", "a", "c"]])
        pd.testing.assert_frame_equal(shuffled[list("abcd")], expected)


class TestDtypes:
    def test_float32_target_keeps_dtype(self, frame):
        out = quiet(imput_model="RandomForest").fit_transform(frame.astype("float32"))
        assert out.isna().sum().sum() == 0
        assert set(map(str, out.dtypes)) == {"float32"}

    def test_nullable_int_target_keeps_dtype_and_integer_values(self, frame):
        rng = np.random.RandomState(3)
        frame["i"] = pd.array(rng.randint(0, 10, len(frame)), dtype="Int64")
        frame.loc[[1, 5, 9], "i"] = pd.NA
        out = quiet(imput_model="RandomForest").fit_transform(frame)
        assert str(out["i"].dtype) == "Int64"
        assert out["i"].isna().sum() == 0
        assert out["i"].between(0, 9).all()

    def test_nullable_float_frame(self, frame):
        out = quiet(imput_model="KNN").fit_transform(frame.astype("Float64"))
        assert out.isna().sum().sum() == 0
        assert set(map(str, out.dtypes)) == {"Float64"}

    def test_nullable_boolean_feature_with_na(self, frame):
        frame["flag"] = pd.array(np.arange(len(frame)) % 2 == 0, dtype="boolean")
        frame.loc[[2, 3], "flag"] = pd.NA
        out = quiet(imput_model="RandomForest").fit_transform(frame)
        assert out[["a", "b"]].isna().sum().sum() == 0
        # booleans are features only: their own NA is left untouched
        assert out["flag"].isna().sum() == 2

    def test_plain_boolean_column_is_not_a_target(self, frame):
        frame["flag"] = np.arange(len(frame)) % 2 == 0
        imputer = quiet(imput_model="KNN").fit(frame)
        assert "flag" not in imputer.get_state().column_order

    def test_datetime_column_is_passed_through(self, frame, caplog):
        frame["ts"] = pd.date_range("2024-01-01", periods=len(frame), freq="D")
        with caplog.at_level(logging.WARNING):
            out = quiet(imput_model="RandomForest").fit_transform(frame)
        assert out[["a", "b"]].isna().sum().sum() == 0
        pd.testing.assert_series_equal(out["ts"], frame["ts"])
        assert any("passed through unchanged" in rec.message for rec in caplog.records)

    def test_object_column_with_non_string_values(self, frame):
        frame["code"] = pd.Series([1, 2, 3, 4] * 50, dtype="object")
        out = quiet(imput_model="RandomForest").fit_transform(frame)
        assert out[["a", "b"]].isna().sum().sum() == 0

    def test_duplicate_index_labels(self, frame):
        frame.index = [0, 1] * 100
        out = quiet(imput_model="KNN").fit_transform(frame)
        assert out.isna().sum().sum() == 0
        assert list(out.index) == list(frame.index)


class TestReproducibility:
    @pytest.mark.parametrize(
        "model", ["RandomForest", "ExtraTrees", "GBR", "KNN", "XGBoost", "CatBoost"]
    )
    def test_two_fits_give_identical_imputations(self, frame, model):
        first = quiet(imput_model=model).fit_transform(frame)
        second = quiet(imput_model=model).fit_transform(frame)
        pd.testing.assert_frame_equal(first, second)

    def test_gbr_seed_is_configurable(self, frame):
        imputer = quiet(imput_model="GBR", imputer_configs={"GBR": {"random_state": 7}}).fit(frame)
        assert first_model(imputer).model.random_state == 7


class TestKNNScaling:
    @pytest.fixture
    def mixed_scale(self):
        """`target` depends on `small`; `big` is pure noise on a 1000x scale."""
        rng = np.random.RandomState(5)
        small = rng.randn(400)
        truth = small * 2 + rng.randn(400) * 0.1
        X = pd.DataFrame({"small": small, "big": rng.randn(400) * 1000, "target": truth.copy()})
        mask = rng.rand(400) < 0.25
        X.loc[mask, "target"] = np.nan
        return X, truth, mask

    def _rmse(self, X, truth, mask, **knn):
        out = quiet(imput_model="KNN", imputer_configs={"KNN": knn}).fit_transform(X)
        return float(np.sqrt(np.mean((out.loc[mask, "target"] - truth[mask]) ** 2)))

    def test_scaling_is_on_by_default_and_helps(self, mixed_scale):
        X, truth, mask = mixed_scale
        scaled = self._rmse(X, truth, mask)
        raw = self._rmse(X, truth, mask, scale_features=False)
        assert scaled < 0.5 * raw

    def test_scale_flag_is_not_passed_to_sklearn(self, frame):
        imputer = quiet(imput_model="KNN").fit(frame)
        assert "scale_features" not in first_model(imputer).model.get_params()


class TestSklearnInterop:
    def test_pipeline_step(self, frame):
        from sklearn.linear_model import LinearRegression
        from sklearn.pipeline import Pipeline

        y = np.arange(len(frame), dtype=float)
        pipe = Pipeline([("impute", quiet(imput_model="KNN")), ("model", LinearRegression())])
        pipe.fit(frame, y)
        assert pipe.predict(frame).shape == (len(frame),)

    def test_pipeline_set_output_pandas(self, frame):
        from sklearn.linear_model import LinearRegression
        from sklearn.pipeline import Pipeline

        pipe = Pipeline([("impute", quiet(imput_model="KNN")), ("model", LinearRegression())])
        pipe.set_output(transform="pandas")
        pipe.fit(frame, np.arange(len(frame), dtype=float))
        assert pipe[:-1].get_feature_names_out().tolist() == list("abcd")

    def test_clone_round_trips_parameters(self):
        from sklearn.base import clone

        original = quiet(
            imput_model="GBR", imputer_configs={"n_estimators": 11}, feature_fill_strategy="median"
        )
        copy = clone(original)
        assert copy is not original
        assert copy.get_params() == original.get_params()
        assert not copy.is_fitted

    def test_set_params_takes_effect_at_fit(self, frame):
        imputer = quiet(imput_model="RandomForest")
        imputer.set_params(imput_model="KNN", feature_fill_strategy="median")
        imputer.fit(frame)
        assert imputer.strategy == ImputationStrategy.KNN
        assert imputer.get_summary()["feature_fill_strategy"] == "median"

    def test_show_progress_can_be_switched_off_after_fit(self, frame):
        imputer = MLimputer(imput_model="KNN").fit(frame.iloc[:50])
        assert imputer._should_show_progress() is True
        imputer.set_params(show_progress=False)
        assert imputer._should_show_progress() is False

    def test_check_is_fitted(self, frame):
        from sklearn.exceptions import NotFittedError
        from sklearn.utils.validation import check_is_fitted

        imputer = quiet(imput_model="KNN")
        with pytest.raises(NotFittedError):
            check_is_fitted(imputer)
        check_is_fitted(imputer.fit(frame))

    def test_fit_exposes_feature_names(self, frame):
        imputer = quiet(imput_model="KNN").fit(frame)
        assert imputer.n_features_in_ == 4
        assert imputer.feature_names_in_.tolist() == list("abcd")


class TestPersistence:
    def test_pickle_round_trip_gives_identical_output(self, frame):
        imputer = quiet(imput_model="ExtraTrees").fit(frame)
        restored = pickle.loads(pickle.dumps(imputer))
        pd.testing.assert_frame_equal(restored.transform(frame), imputer.transform(frame))

    def test_state_from_an_older_release_is_upgraded(self, frame):
        """Pickles written by <= 2.1.0 lack the attributes added later."""
        imputer = quiet(imput_model="ExtraTrees").fit(frame)
        expected = imputer.transform(frame)

        state = dict(imputer.__dict__)
        for attr in (
            "imput_model",
            "imputer_configs",
            "feature_fill_strategy",
            "show_progress",
            "unseen_missing",
            "_config_key",
            "_feature_columns",
            "_fallback_values",
            "_integer_columns",
            "feature_names_in_",
            "n_features_in_",
        ):
            state.pop(attr, None)

        legacy = MLimputer.__new__(MLimputer)
        legacy.__setstate__(state)

        pd.testing.assert_frame_equal(legacy.transform(frame), expected)
        assert legacy.get_params()["imput_model"] == "ExtraTrees"


class TestNoSideEffects:
    def test_catboost_writes_nothing_to_cwd(self, frame, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        quiet(imput_model="CatBoost").fit(frame)
        assert list(tmp_path.iterdir()) == []

    def test_generator_does_not_touch_global_numpy_rng(self):
        np.random.seed(123)
        expected = np.random.rand()
        np.random.seed(123)
        ImputationDatasetGenerator(random_state=42).quick_regression(n_samples=50, n_features=4)
        assert np.random.rand() == expected

    def test_transform_does_not_modify_input(self, frame):
        snapshot = frame.copy()
        imputer = quiet(imput_model="KNN").fit(frame)
        imputer.transform(frame)
        pd.testing.assert_frame_equal(frame, snapshot)


class TestEncoderRobustness:
    def test_non_string_object_values_get_distinct_codes(self):
        X = pd.DataFrame({"code": pd.Series([1, 2, 3] * 5, dtype="object")})
        assert AutoLabelEncoder().fit(X).transform(X)["code"].nunique() == 3

    def test_mixed_type_object_column(self):
        X = pd.DataFrame({"code": pd.Series([1, "a", 2.5, "b"] * 5, dtype="object")})
        assert AutoLabelEncoder().fit(X).transform(X)["code"].nunique() == 4

    def test_category_dtype_with_missing_values(self):
        X = pd.DataFrame({"c": pd.Categorical(["x", "y", None, "x", "z"])})
        enc = AutoLabelEncoder().fit(X)
        out = enc.transform(X)
        assert out["c"].dtype == np.int64
        assert out.loc[2, "c"] == enc.get_encoder_info()["c"]["unknown_index"]

    def test_missing_and_unseen_share_the_unknown_code(self):
        train = pd.DataFrame({"c": ["a", "b", "a"]})
        enc = AutoLabelEncoder().fit(train)
        out = enc.transform(pd.DataFrame({"c": ["a", "zzz", None]}))
        unknown = enc.get_encoder_info()["c"]["unknown_index"]
        assert out["c"].tolist()[1:] == [unknown, unknown]
        assert out["c"].iloc[0] != unknown

    def test_inverse_transform_maps_bad_codes_to_unknown(self):
        train = pd.DataFrame({"c": ["a", "b", "a"]})
        enc = AutoLabelEncoder().fit(train)
        code_a = int(enc.transform(pd.DataFrame({"c": ["a"]}))["c"].iloc[0])
        decoded = enc.inverse_transform(pd.DataFrame({"c": [code_a, 99, np.nan]}))
        assert decoded["c"].tolist() == ["a", "Unknown", "Unknown"]

    def test_refit_forgets_previous_columns(self):
        enc = AutoLabelEncoder().fit(pd.DataFrame({"old": ["a", "b"]}))
        enc.fit(pd.DataFrame({"new": ["x", "y"]}))
        assert list(enc.get_encoder_info()) == ["new"]

    def test_state_without_lookup_tables_is_upgraded(self):
        X = pd.DataFrame({"c": ["a", "b", "c", "a"]})
        enc = AutoLabelEncoder().fit(X)
        state = dict(enc.__dict__)
        state.pop("_mappings")
        legacy = AutoLabelEncoder.__new__(AutoLabelEncoder)
        legacy.__setstate__(state)
        pd.testing.assert_frame_equal(legacy.transform(X), enc.transform(X))


class TestSimpleImputerRobustness:
    def test_column_without_observed_values_keeps_shape(self):
        X = pd.DataFrame({"a": [1.0, np.nan, 3.0], "empty": [np.nan] * 3, "c": [1.0, 2.0, np.nan]})
        out = AutoSimpleImputer().fit(X).transform(X)
        assert out.shape == X.shape
        assert out.isna().sum().sum() == 0
        assert out["empty"].tolist() == [0.0, 0.0, 0.0]
        assert out.loc[2, "c"] == 1.5

    def test_invalid_strategy_rejected(self):
        with pytest.raises(ValueError, match="strategy"):
            AutoSimpleImputer(strategy="mode")

    def test_most_frequent_picks_smallest_tie(self):
        X = pd.DataFrame({"a": [2.0, 2.0, 1.0, 1.0, np.nan]})
        assert AutoSimpleImputer(strategy="most_frequent").fit(X).transform(X).loc[4, "a"] == 1.0

    def test_constant_strategy(self):
        X = pd.DataFrame({"a": [1.0, np.nan]})
        out = AutoSimpleImputer(strategy="constant", fill_value=-1).fit(X).transform(X)
        assert out.loc[1, "a"] == -1

    def test_complete_integer_column_keeps_dtype(self):
        X = pd.DataFrame({"i": [1, 2, 3], "f": [1.0, np.nan, 3.0]})
        out = AutoSimpleImputer().fit(X).transform(X)
        assert out["i"].dtype == X["i"].dtype

    def test_nullable_integer_with_missing_is_filled(self):
        X = pd.DataFrame({"i": pd.array([1, None, 4], dtype="Int64")})
        out = AutoSimpleImputer().fit(X).transform(X)
        assert out["i"].tolist() == [1.0, 2.5, 4.0]

    def test_statistics_property(self):
        X = pd.DataFrame({"a": [1.0, 3.0, np.nan]})
        assert AutoSimpleImputer().fit(X).statistics_ == {"a": 2.0}
