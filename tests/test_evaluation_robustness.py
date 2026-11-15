"""Regression tests for cross-validation, the Evaluator, metrics, splitting,
serialization, logging and the dataset generator."""

import json
import logging
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier

import mlimputer
from mlimputer.data.data_generator import ImputationDatasetGenerator
from mlimputer.evaluation.abstract import unique_model_names
from mlimputer.evaluation.cross_validation import (
    CrossValidationConfig,
    CrossValidator,
    cross_validation,
)
from mlimputer.evaluation.evaluator import Evaluator
from mlimputer.evaluation.metrics import MetricsCalculator, MetricsResult
from mlimputer.utils.constants import FoldStrategy, ProblemType
from mlimputer.utils.logging import logger
from mlimputer.utils.serialization import ModelSerializer
from mlimputer.utils.splitter import DataSplitter, adjusted_train_test_split


def classification_frame(n=300, positive_rate=0.08, labels="int", seed=1):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame(rng.randn(n, 4), columns=list("abcd"))
    y = (rng.rand(n) < positive_rate).astype(int)
    X["a"] += y * 2
    for col in "ab":
        X.loc[rng.rand(n) < 0.15, col] = np.nan
    if labels == "str":
        X["target"] = np.where(y == 1, "yes", "no")
    elif labels == "category":
        X["target"] = pd.Categorical(np.where(y == 1, "yes", "no"))
    else:
        X["target"] = y
    return X


def regression_frame(n=150, seed=2):
    rng = np.random.RandomState(seed)
    df = pd.DataFrame(rng.randn(n, 3), columns=list("abc"))
    df["target"] = df["c"] * 2 + rng.randn(n) * 0.1
    df.loc[rng.rand(n) < 0.2, "a"] = np.nan
    return df


def tree():
    return DecisionTreeClassifier(max_depth=3, random_state=0)


def quiet_cv(**kwargs):
    return CrossValidator(CrossValidationConfig(verbose=0, **kwargs))


class TestFoldStrategy:
    def _positives_per_fold(self, config):
        df = classification_frame(300, 0.05)
        cv = CrossValidator(config)
        cv._problem_type = ProblemType.BINARY_CLASSIFICATION
        y = df["target"]
        return [
            int(y.iloc[val].sum()) for _, val in cv._create_splits(df.drop(columns="target"), y)
        ]

    def test_classification_is_stratified_by_default(self):
        counts = self._positives_per_fold(CrossValidationConfig(n_splits=5))
        assert max(counts) - min(counts) <= 1

    def test_explicit_kfold_is_respected(self):
        from sklearn.model_selection import KFold

        df = classification_frame(300, 0.05)
        cv = CrossValidator(CrossValidationConfig(n_splits=5, fold_strategy=FoldStrategy.KFOLD))
        cv._problem_type = ProblemType.BINARY_CLASSIFICATION
        X = df.drop(columns="target")
        got = [val.tolist() for _, val in cv._create_splits(X, df["target"])]
        want = [val.tolist() for _, val in KFold(5, shuffle=True, random_state=42).split(X)]
        assert got == want

    def test_fold_strategy_accepts_strings(self):
        assert CrossValidationConfig(fold_strategy="stratified").fold_strategy is (
            FoldStrategy.STRATIFIED
        )

    def test_regression_never_stratifies(self):
        df = regression_frame().fillna(0)
        result = quiet_cv(n_splits=3, fold_strategy="stratified").validate(
            df, "target", [LinearRegression()]
        )
        assert result.n_folds == 3

    def test_n_splits_below_two_rejected(self):
        with pytest.raises(ValueError, match="n_splits"):
            CrossValidationConfig(n_splits=1)

    def test_shuffle_false_works(self):
        df = regression_frame().fillna(0)
        quiet_cv(n_splits=3, shuffle=False).validate(df, "target", [LinearRegression()])


class TestCrossValidatorBehaviour:
    def test_std_columns_reported_by_default(self):
        df = classification_frame().fillna(0)
        cv = quiet_cv(n_splits=3)
        cv.validate(df, "target", [tree()])
        aggregate = cv.get_leaderboard().query("Fold == 'Aggregate'")
        assert "F1 Std" in aggregate.columns
        assert aggregate["F1 Std"].notna().all()

    def test_same_class_models_stay_separate(self):
        df = classification_frame().fillna(0)
        cv = quiet_cv(n_splits=3)
        cv.validate(
            df,
            "target",
            [DecisionTreeClassifier(max_depth=1), DecisionTreeClassifier(max_depth=6)],
        )
        aggregate = cv.get_leaderboard().query("Fold == 'Aggregate'")
        assert sorted(aggregate["Model"]) == [
            "DecisionTreeClassifier_1",
            "DecisionTreeClassifier_2",
        ]

    def test_unique_model_names_helper(self):
        models = [tree(), LinearRegression(), tree()]
        assert unique_model_names(models) == [
            "DecisionTreeClassifier_1",
            "LinearRegression",
            "DecisionTreeClassifier_2",
        ]

    def test_callers_estimators_are_not_fitted(self):
        model = tree()
        quiet_cv(n_splits=3).validate(classification_frame().fillna(0), "target", [model])
        assert not hasattr(model, "tree_")

    def test_missing_target_values_raise(self):
        df = regression_frame().fillna(0)
        df.loc[0, "target"] = np.nan
        with pytest.raises(ValueError, match="missing value"):
            quiet_cv(n_splits=3).validate(df, "target", [LinearRegression()])

    def test_category_dtype_target(self):
        df = classification_frame(labels="category").fillna(0)
        cv = quiet_cv(n_splits=3)
        cv.validate(df, "target", [tree()])
        assert cv.get_failures() == []

    def test_positive_class_is_fixed_across_folds(self):
        df = classification_frame().fillna(0)
        cv = quiet_cv(n_splits=3)
        cv.validate(df, "target", [tree()])
        assert cv._pos_label == 1

    def test_legacy_function_default_models_argument(self):
        with pytest.raises(ValueError, match="No models"):
            cross_validation(regression_frame().fillna(0), "target")


class TestEvaluatorValidation:
    def test_unknown_strategy_fails_at_init(self):
        with pytest.raises(ValueError, match="Unknown imputation model"):
            Evaluator(["NotAModel"], classification_frame(), "target")

    def test_empty_strategy_list_fails(self):
        with pytest.raises(ValueError, match="at least one"):
            Evaluator([], classification_frame(), "target")

    def test_missing_target_column_fails(self):
        with pytest.raises(ValueError, match="not found"):
            Evaluator(["KNN"], classification_frame(), "nope")

    def test_missing_target_values_fail(self):
        df = regression_frame()
        df.loc[0, "target"] = np.nan
        with pytest.raises(ValueError, match="missing value"):
            Evaluator(["KNN"], df, "target")

    def test_invalid_hyperparameter_fails_at_init(self):
        with pytest.raises(Exception, match="n_neighbors|greater than"):
            Evaluator(
                ["KNN"], regression_frame(), "target", hparameters={"KNN": {"n_neighbors": -1}}
            )

    def test_non_dataframe_train_fails(self):
        with pytest.raises(TypeError, match="DataFrame"):
            Evaluator(["KNN"], regression_frame().to_numpy(), "target")


class TestEvaluatorBehaviour:
    def test_nan_only_in_a_validation_fold_does_not_drop_the_fold(self):
        df = regression_frame()
        df.loc[[3], "b"] = np.nan  # a single NaN: lives in exactly one validation fold
        ev = Evaluator(["KNN"], df, "target", n_splits=3)
        leaderboard = ev.evaluate_imputation_models([LinearRegression()])
        assert ev.get_failures() == []
        assert len(leaderboard.query("Fold != 'Aggregate'")) == 3

    def test_test_set_with_unseen_label_is_scored(self):
        train = classification_frame(200, 0.3, labels="str")
        test = classification_frame(60, 0.3, labels="str", seed=9)
        test.loc[0, "target"] = "maybe"
        ev = Evaluator(["KNN"], train, "target", n_splits=2)
        result = ev.evaluate_test_set(test, "KNN", [tree()])
        assert len(result) == 1
        assert 0 < result.loc[0, "accuracy"] < 1

    def test_test_set_metrics_match_integer_encoding(self):
        """String labels and their 0/1 encoding must score identically."""
        train_s = classification_frame(200, 0.3, labels="str")
        test_s = classification_frame(60, 0.3, labels="str", seed=9)
        train_i = classification_frame(200, 0.3)
        test_i = classification_frame(60, 0.3, seed=9)
        cols = ["accuracy", "precision", "recall", "f1"]
        res_s = Evaluator(["KNN"], train_s, "target", n_splits=2).evaluate_test_set(
            test_s, "KNN", [tree()]
        )
        res_i = Evaluator(["KNN"], train_i, "target", n_splits=2).evaluate_test_set(
            test_i, "KNN", [tree()]
        )
        np.testing.assert_allclose(res_s[cols].to_numpy(), res_i[cols].to_numpy())

    def test_test_set_fits_the_imputer_once(self, monkeypatch):
        import mlimputer.evaluation.evaluator as module

        calls = []
        original = module.MLimputer.fit

        def spy(self, *args, **kwargs):
            calls.append(1)
            return original(self, *args, **kwargs)

        ev = Evaluator(["KNN"], classification_frame(200, 0.3), "target", n_splits=2)
        monkeypatch.setattr(module.MLimputer, "fit", spy)
        ev.evaluate_test_set(classification_frame(60, 0.3, seed=9), "KNN", [tree()])
        assert len(calls) == 1

    def test_test_frame_without_target_fails(self):
        ev = Evaluator(["KNN"], classification_frame(200, 0.3), "target", n_splits=2)
        with pytest.raises(ValueError, match="not found"):
            ev.evaluate_test_set(classification_frame(60).drop(columns="target"), "KNN", [tree()])

    def test_summary_reports_best_model_and_spread(self):
        ev = Evaluator(["KNN"], regression_frame(), "target", n_splits=3)
        ev.evaluate_imputation_models([LinearRegression()])
        best = ev.get_summary_report()["best_performance"]
        assert best["model"] == "LinearRegression"
        assert best["std"] >= 0

    def test_metric_comparison_includes_std(self):
        ev = Evaluator(["KNN", "ExtraTrees"], regression_frame(), "target", n_splits=3)
        ev.evaluate_imputation_models([LinearRegression()])
        comparison = ev.get_metric_comparison()
        assert {"MAE Mean", "MAE Std"} <= set(comparison.columns)
        assert comparison["MAE Mean"].is_monotonic_increasing


class TestMetrics:
    def test_to_dict_without_problem_type(self):
        assert (
            MetricsResult(problem_type=None, metrics={"a": 1.0}).to_dict()["problem_type"] is None
        )

    def test_fold_without_positives_does_not_flip_positive_class(self):
        result = MetricsCalculator.calculate_binary_metrics(
            np.array([0, 0, 0, 0]), np.array([0, 1, 0, 0])
        )
        assert result.metrics["precision"] == 0.0
        assert result.metrics["accuracy"] == 0.75

    def test_explicit_pos_label(self):
        y_true = np.array(["no", "yes", "yes", "no"])
        y_pred = np.array(["no", "yes", "no", "no"])
        as_yes = MetricsCalculator.calculate_binary_metrics(y_true, y_pred, pos_label="yes")
        as_no = MetricsCalculator.calculate_binary_metrics(y_true, y_pred, pos_label="no")
        assert as_yes.metrics["recall"] == 0.5
        assert as_no.metrics["recall"] == 1.0

    def test_third_label_counts_as_error_instead_of_raising(self):
        result = MetricsCalculator.calculate_binary_metrics(
            np.array([0, 1, -1, 1]), np.array([0, 1, 0, 0]), pos_label=1
        )
        assert result.metrics["accuracy"] == 0.5
        assert result.metrics["recall"] == 0.5


class TestSplitter:
    def test_three_way_stratified_split_keeps_class_ratio(self):
        y = pd.Series(np.r_[np.zeros(900), np.ones(100)].astype(int))
        X = pd.DataFrame({"x": np.arange(1000)})
        X_tr, X_va, X_te, y_tr, y_va, y_te = DataSplitter(42).split(
            X, y, test_size=0.2, val_size=0.2, stratify=y.to_numpy()
        )
        assert [round(float(part.mean()), 3) for part in (y_tr, y_va, y_te)] == [0.1, 0.1, 0.1]
        # rows and labels still belong together
        for X_part, y_part in ((X_tr, y_tr), (X_va, y_va), (X_te, y_te)):
            assert ((X_part["x"] >= 900).astype(int).to_numpy() == y_part.to_numpy()).all()

    def test_three_way_split_sizes(self):
        X = pd.DataFrame({"x": range(100)})
        train, val, test = DataSplitter().split(X, test_size=0.2, val_size=0.2)
        assert (len(train), len(val), len(test)) == (60, 20, 20)

    @pytest.mark.parametrize("test_size, val_size", [(0.6, 0.5), (0.5, 0.5), (0.2, 0.0)])
    def test_impossible_sizes_rejected(self, test_size, val_size):
        with pytest.raises(ValueError, match="test_size and val_size"):
            DataSplitter().split(
                pd.DataFrame({"x": range(100)}), test_size=test_size, val_size=val_size
            )

    def test_adjusted_split_honours_shuffle(self):
        train, _ = adjusted_train_test_split(
            pd.DataFrame({"x": range(100)}), test_size=0.3, shuffle=False
        )
        assert train["x"].tolist() == list(range(70))

    def test_adjusted_split_rejects_unknown_options(self):
        with pytest.raises(TypeError, match="Unexpected option"):
            adjusted_train_test_split(pd.DataFrame({"x": range(10)}), tset_size=0.3)


class TestSerialization:
    def test_callers_metadata_is_not_mutated(self, tmp_path):
        metadata = {"a": 1}
        ModelSerializer.save({"x": 1}, tmp_path / "obj.joblib", metadata=metadata)
        assert metadata == {"a": 1}

    def test_sidecar_records_versions(self, tmp_path):
        ModelSerializer.save({"x": 1}, tmp_path / "obj.joblib", metadata={"a": 1})
        sidecar = json.loads((tmp_path / "obj.meta.json").read_text())
        assert sidecar["mlimputer_version"] == mlimputer.__version__
        assert {"a", "format", "save_timestamp", "python_version"} <= set(sidecar)

    def test_version_mismatch_is_reported(self, tmp_path, caplog):
        path = tmp_path / "obj.joblib"
        ModelSerializer.save({"x": 1}, path, metadata={"mlimputer_version": "0.0.1"})
        with caplog.at_level(logging.WARNING):
            _, metadata = ModelSerializer.load_with_metadata(path)
        assert metadata["mlimputer_version"] == "0.0.1"
        assert any("0.0.1" in rec.message for rec in caplog.records)


class TestLogging:
    def test_set_level_changes_console_threshold(self):
        console = [
            h
            for h in logger.logger.handlers
            if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        ]
        previous = console[0].level
        try:
            logger.set_level("WARNING")
            assert all(h.level == logging.WARNING for h in console)
            logger.set_level(logging.DEBUG)
            assert all(h.level == logging.DEBUG for h in console)
        finally:
            logger.set_level(previous)

    def test_set_level_rejects_unknown_name(self):
        with pytest.raises(ValueError, match="Unknown log level"):
            logger.set_level("LOUD")

    def _import_in_subprocess(self, env_overrides):
        src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(mlimputer.__file__))))
        env = {k: v for k, v in os.environ.items() if k != "MLIMPUTER_LOG_DIR"}
        env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
        env.update(env_overrides)
        code = (
            "import logging, mlimputer;"
            "print('files', sum(isinstance(h, logging.FileHandler) "
            "for h in logging.getLogger('MLimputer').handlers))"
        )
        return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)

    @pytest.mark.skipif(
        sys.platform.startswith("win") or (hasattr(os, "geteuid") and os.geteuid() == 0),
        reason="needs POSIX permissions and a non-root user",
    )
    def test_import_survives_unwritable_log_location(self, tmp_path):
        locked = tmp_path / "home"
        locked.mkdir()
        locked.chmod(0o500)
        try:
            result = self._import_in_subprocess({"HOME": str(locked)})
        finally:
            locked.chmod(0o700)
        assert result.returncode == 0, result.stderr
        assert "files 0" in result.stdout

    def test_file_logging_can_be_disabled(self, tmp_path):
        result = self._import_in_subprocess(
            {"MLIMPUTER_DISABLE_FILE_LOGS": "1", "MLIMPUTER_LOG_DIR": str(tmp_path / "logs")}
        )
        assert result.returncode == 0, result.stderr
        assert "files 0" in result.stdout
        assert not (tmp_path / "logs").exists()


class TestGenerator:
    def test_five_classes_with_five_features(self):
        _, y = ImputationDatasetGenerator(42).quick_multiclass(
            n_samples=200, n_features=5, n_classes=5
        )
        assert y.nunique() == 5

    def test_too_few_features_for_classes_is_explained(self):
        with pytest.raises(ValueError, match="increase n_features"):
            ImputationDatasetGenerator(42).quick_multiclass(
                n_samples=200, n_features=3, n_classes=5
            )

    def test_same_seed_gives_same_dataset(self):
        first, _ = ImputationDatasetGenerator(7).quick_regression(
            n_samples=80, n_features=4, n_categorical=1
        )
        second, _ = ImputationDatasetGenerator(7).quick_regression(
            n_samples=80, n_features=4, n_categorical=1
        )
        pd.testing.assert_frame_equal(first, second)

    def test_two_generators_do_not_share_a_stream(self):
        gen_a = ImputationDatasetGenerator(7)
        ImputationDatasetGenerator(99).quick_regression(n_samples=80, n_features=4)
        first, _ = gen_a.quick_regression(n_samples=80, n_features=4)
        second, _ = ImputationDatasetGenerator(7).quick_regression(n_samples=80, n_features=4)
        pd.testing.assert_frame_equal(first, second)
