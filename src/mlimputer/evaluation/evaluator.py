import numpy as np
import pandas as pd

from typing import List, Dict, Any, Optional, Union, Literal, Tuple
from dataclasses import dataclass, field

from sklearn.base import BaseEstimator
from sklearn.preprocessing import LabelEncoder

from mlimputer.imputation import MLimputer
from mlimputer.core.strategy_mapper import StrategyMapper
from mlimputer.schemas.parameters import imputer_parameters
from mlimputer.preprocessing.encoders import AutoLabelEncoder
from mlimputer.evaluation.abstract import unique_model_names
from mlimputer.evaluation.metrics import MetricsCalculator
from mlimputer.evaluation.cross_validation import CrossValidator
from mlimputer.evaluation.detection import detect_problem_type
from mlimputer.utils.constants import (
    ProblemType,
    ResultColumn,
    MetricAggregation,
    CrossValidationConfig,
)
from mlimputer.utils.logging import logger


@dataclass
class EvaluatorConfig:
    """Configuration for model evaluator."""

    imputation_models: List[str] = field(default_factory=list)
    n_splits: int = 3
    verbose: int = 1
    parallel: bool = False
    n_jobs: int = 1


class Evaluator:
    """Advanced evaluator for comparing imputation strategies."""

    def __init__(
        self,
        imputation_models: List[str],
        train: pd.DataFrame,
        target: str,
        n_splits: int = 3,
        hparameters: Optional[Dict[str, Dict[str, Any]]] = None,
        problem_type: Optional[
            Union[
                ProblemType,
                Literal["regression", "binary_classification", "multiclass_classification"],
            ]
        ] = None,
    ):
        """Initialize evaluator.

        All arguments are validated here, so an unknown strategy name, an
        invalid hyperparameter, a missing target column or missing target
        values raise immediately instead of surfacing later as a list of
        failed folds.
        """
        self._validate_frame(train, target, role="train")
        if not imputation_models:
            raise ValueError("imputation_models must contain at least one strategy name")
        unknown = [m for m in imputation_models if StrategyMapper.canonical_name(m) is None]
        if unknown:
            raise ValueError(
                f"Unknown imputation model(s): {unknown}. "
                f"Available: {sorted(StrategyMapper.ENUM_TO_STRING.values())}"
            )

        self.config = EvaluatorConfig(imputation_models=list(imputation_models), n_splits=n_splits)
        self.train = train
        self.target = target
        self.hparameters = hparameters or imputer_parameters()

        # Building each imputer once validates its hyperparameters up front.
        for imput_model in self.config.imputation_models:
            MLimputer(imput_model=imput_model, imputer_configs=self.hparameters)

        self.categorical_dtypes = {"object", "category", "string"}

        self.label_encoder: Optional[AutoLabelEncoder] = None
        self.target_encoder: Optional[LabelEncoder] = None
        self.cv_validator = CrossValidator(CrossValidationConfig(n_splits=n_splits))
        self.leaderboard: Optional[pd.DataFrame] = None
        self.best_imputer: Optional[str] = None
        self.failures: List[dict] = []

        if problem_type is not None:
            self.problem_type = ProblemType(problem_type)
            logger.info(f"Using user-specified problem type: {self.problem_type.value}")
        else:
            self.problem_type = self._detect_problem_type()
            logger.info(f"Auto-detected problem type: {self.problem_type.value}")

        logger.info(
            f"Initialized Evaluator for {self.problem_type.value} "
            f"with {len(imputation_models)} imputation strategies"
        )

    def _validate_frame(self, data: pd.DataFrame, target: str, role: str) -> None:
        """Checks shared by the train frame and any test frame."""
        if not isinstance(data, pd.DataFrame):
            raise TypeError(f"{role} must be a pandas DataFrame, got {type(data).__name__}")
        if data.empty:
            raise ValueError(f"{role} DataFrame is empty")
        if target not in data.columns:
            raise ValueError(f"Target column '{target}' not found in the {role} DataFrame")
        n_missing = int(data[target].isna().sum())
        if n_missing:
            raise ValueError(
                f"Target column '{target}' has {n_missing} missing value(s) in the {role} "
                f"DataFrame. The supervised target is never imputed; drop or fill those rows."
            )

    def evaluate_imputation_models(self, models: List[BaseEstimator]) -> pd.DataFrame:
        """Evaluate different imputation models using cross-validation.

        Imputation and label encoding are fit per-fold on the training split
        only and then applied to the validation split. This prevents the
        leakage that occurs when imputation statistics learned from the
        held-out fold inflate validation scores.

        Every fold trains a fresh clone of each model, so the objects in
        ``models`` are not modified.
        """
        all_results = []
        self.failures = []

        for imput_model in self.config.imputation_models:
            logger.info(f"Evaluating imputation model: {imput_model}")

            # The default argument binds the current strategy (avoids late binding).
            def _preprocessor(X_train, X_val, _imp=imput_model):
                return self._fold_preprocess(X_train, X_val, _imp)

            self.cv_validator.validate(
                X=self.train,
                target=self.target,
                models=models,
                problem_type=self.problem_type,
                preprocessor=_preprocessor,
            )

            for failure in self.cv_validator.get_failures():
                self.failures.append({**failure, "imputation_model": imput_model})

            cv_leaderboard = self.cv_validator.get_leaderboard()
            cv_leaderboard[ResultColumn.IMPUTER_MODEL.value] = imput_model
            all_results.append(cv_leaderboard)

        if not all_results:
            self.leaderboard = pd.DataFrame()
            return self.leaderboard

        self.leaderboard = pd.concat(all_results, ignore_index=True)

        self._identify_best_imputer()

        if self.failures:
            logger.warning(
                f"{len(self.failures)} per-fold failure(s) recorded — see Evaluator.get_failures()"
            )

        return self.leaderboard

    def get_failures(self) -> List[dict]:
        """Return per-fold failures collected during evaluate_imputation_models."""
        return list(getattr(self, "failures", []))

    def _fold_preprocess(
        self,
        X_train: pd.DataFrame,
        X_val: pd.DataFrame,
        imput_model: str,
        keep_encoder: bool = False,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Fit MLimputer and AutoLabelEncoder on X_train, apply to both halves.

        Called inside each CV fold so leakage is contained — neither the
        imputer's per-column models nor the categorical encoder ever see
        the validation rows. Also used by evaluate_test_set, with the full
        train frame as X_train and the test frame as X_val.
        """
        # 1. Imputation: fit on train, transform both halves.
        mli = MLimputer(
            imput_model=imput_model, imputer_configs=self.hparameters, show_progress=False
        )
        mli.fit(X=X_train)
        X_train_imp = mli.transform(X=X_train)
        X_val_imp = mli.transform(X=X_val)

        # 2. Encoding: fit on train, transform validation.
        cat_cols = X_train_imp.select_dtypes(include=self.categorical_dtypes).columns.tolist()
        if cat_cols:
            encoder = AutoLabelEncoder()
            encoder.fit(X_train_imp[cat_cols])
            X_train_imp = encoder.transform(X_train_imp)
            X_val_imp = encoder.transform(X_val_imp)
            if keep_encoder:
                self.label_encoder = encoder

        return X_train_imp, X_val_imp

    def evaluate_test_set(
        self, test: pd.DataFrame, imput_model: str, models: List[BaseEstimator]
    ) -> pd.DataFrame:
        """Evaluate models on test set with specified imputation.

        One imputer (and one categorical encoder) is fit on the train
        features and applied to both train and test. Each model is then fit
        on the imputed train data **in place** — after the call the objects
        in ``models`` are fitted and ready to use — and scored on the test
        data.

        A classification label present in ``test`` but absent from ``train``
        cannot be predicted by any model; those rows are kept and scored as
        errors, with a warning.
        """
        logger.info(f"Evaluating test set with imputation model: {imput_model}")
        self._validate_frame(test, self.target, role="test")
        if not models:
            raise ValueError("No models provided for evaluation")

        # Impute + encode features: fit on train only, apply to both.
        X_train, X_test = self._fold_preprocess(
            self.train.drop(columns=[self.target]),
            test.drop(columns=[self.target]),
            imput_model,
            keep_encoder=True,
        )
        y_train, y_test, pos_label = self._prepare_targets(
            self.train[self.target], test[self.target]
        )

        results_list = []

        for model, model_name in zip(models, unique_model_names(models)):
            logger.info(f"Testing model: {model_name}")

            try:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)

                if self.problem_type == ProblemType.REGRESSION:
                    metrics_result = MetricsCalculator.calculate_regression_metrics(y_test, y_pred)
                elif self.problem_type == ProblemType.BINARY_CLASSIFICATION:
                    metrics_result = MetricsCalculator.calculate_binary_metrics(
                        y_test, y_pred, pos_label=pos_label
                    )
                else:  # MULTICLASS_CLASSIFICATION
                    metrics_result = MetricsCalculator.calculate_multiclass_metrics(y_test, y_pred)

                result_row = {
                    ResultColumn.MODEL.value: model_name,
                    ResultColumn.IMPUTER_MODEL.value: imput_model,
                }
                result_row.update(metrics_result.metrics)
                results_list.append(result_row)

            except Exception as e:
                logger.error(f"Error testing {model_name}: {str(e)}")
                continue

        return pd.DataFrame(results_list)

    def get_best_imputer(self) -> str:
        """Get the best performing imputation model."""
        if self.best_imputer is None:
            self._identify_best_imputer()

        if self.best_imputer is None:
            raise ValueError("No best imputer identified. Run evaluation first.")

        return self.best_imputer

    def _detect_problem_type(self) -> ProblemType:
        """Detect problem type from target automatically (shared detector)."""
        return detect_problem_type(self.train[self.target])

    def _prepare_targets(
        self, y_train: pd.Series, y_test: pd.Series
    ) -> Tuple[np.ndarray, np.ndarray, Any]:
        """Return (y_train, y_test, pos_label) ready for fitting and scoring.

        Label-like classification targets (object / string / category) are
        integer-encoded with an encoder fit on the TRAIN labels only. A test
        label unseen in training maps to -1, a class no model can output, so
        those rows count as misclassified rather than breaking the encoder.
        ``pos_label`` is the positive class for binary problems (the last
        label in sorted order, as in cross-validation), else None.
        """
        is_classification = self.problem_type in (
            ProblemType.BINARY_CLASSIFICATION,
            ProblemType.MULTICLASS_CLASSIFICATION,
        )
        label_like = (
            pd.api.types.is_object_dtype(y_train)
            or pd.api.types.is_string_dtype(y_train)
            or isinstance(y_train.dtype, pd.CategoricalDtype)
        )

        if is_classification and label_like:
            self.target_encoder = LabelEncoder()
            train_values = self.target_encoder.fit_transform(np.asarray(y_train))
            codes = {label: code for code, label in enumerate(self.target_encoder.classes_)}
            test_values = np.array([codes.get(label, -1) for label in np.asarray(y_test)])

            n_unseen = int((test_values == -1).sum())
            if n_unseen:
                logger.warning(
                    f"{n_unseen} test row(s) carry a target label that never occurs in the "
                    f"training data; they are scored as errors."
                )
        else:
            train_values, test_values = np.asarray(y_train), np.asarray(y_test)

        pos_label = None
        if self.problem_type == ProblemType.BINARY_CLASSIFICATION:
            labels = np.unique(train_values)
            pos_label = labels[-1] if len(labels) > 0 else None

        return train_values, test_values, pos_label

    def _identify_best_imputer(self) -> None:
        """Identify best performing imputation model."""
        if self.leaderboard is None or self.leaderboard.empty:
            logger.warning("No leaderboard available to identify best imputer")
            return

        aggregate_results = self.leaderboard[
            self.leaderboard[ResultColumn.FOLD.value] == ResultColumn.AGGREGATE.value
        ]

        if aggregate_results.empty:
            logger.warning("No aggregate results found")
            return

        primary_metric = MetricsCalculator.get_primary_metric(self.problem_type)
        metric_direction = MetricsCalculator.get_metric_direction(primary_metric)

        uppercase_metric = MetricsCalculator.aggregate_display_name(primary_metric)
        metric_column = f"{uppercase_metric} {MetricAggregation.MEAN.value}"

        if metric_column not in aggregate_results.columns:
            logger.warning(f"Metric column '{metric_column}' not found in results")
            logger.debug(f"Available columns: {aggregate_results.columns.tolist()}")
            return

        ascending = metric_direction == "minimize"
        sorted_results = aggregate_results.sort_values(by=metric_column, ascending=ascending)

        self.best_imputer = sorted_results.iloc[0][ResultColumn.IMPUTER_MODEL.value]
        logger.info(f"Best imputation model identified: {self.best_imputer}")

    def get_summary_report(self) -> Dict[str, Any]:
        """Get comprehensive summary report."""
        if self.leaderboard is None:
            raise ValueError("No evaluation results available")

        primary_metric = MetricsCalculator.get_primary_metric(self.problem_type)

        best_performance = {}
        if self.best_imputer:
            aggregate_results = self.leaderboard[
                (self.leaderboard[ResultColumn.FOLD.value] == ResultColumn.AGGREGATE.value)
                & (self.leaderboard[ResultColumn.IMPUTER_MODEL.value] == self.best_imputer)
            ]
            if not aggregate_results.empty:
                display_metric = MetricsCalculator.aggregate_display_name(primary_metric)
                metric_column = f"{display_metric} {MetricAggregation.MEAN.value}"
                if metric_column in aggregate_results.columns:
                    # Several models share the best imputer: report the best of them.
                    ascending = MetricsCalculator.get_metric_direction(primary_metric) == "minimize"
                    best_row = aggregate_results.sort_values(
                        by=metric_column, ascending=ascending
                    ).iloc[0]
                    best_performance = {
                        "metric": primary_metric,
                        "value": best_row[metric_column],
                        "model": best_row[ResultColumn.MODEL.value],
                    }
                    std_column = f"{display_metric} {MetricAggregation.STD.value}"
                    if std_column in aggregate_results.columns:
                        best_performance["std"] = best_row[std_column]

        return {
            "problem_type": self.problem_type.value,
            "primary_metric": primary_metric,
            "n_imputation_models": len(self.config.imputation_models),
            "n_folds": self.config.n_splits,
            "best_imputer": self.best_imputer,
            "best_performance": best_performance,
            "target_column": self.target,
            "dataset_shape": self.train.shape,
            "n_failures": len(self.failures),
            "leaderboard": self.leaderboard,
        }

    def get_metric_comparison(self, metric_name: str = None) -> pd.DataFrame:
        """Get comparison of a specific metric across imputation models."""
        if self.leaderboard is None:
            raise ValueError("No evaluation results available")

        if metric_name is None:
            metric_name = MetricsCalculator.get_primary_metric(self.problem_type)

        if self.leaderboard.empty:
            return pd.DataFrame(
                columns=[ResultColumn.MODEL.value, ResultColumn.IMPUTER_MODEL.value]
            )

        aggregate_results = self.leaderboard[
            self.leaderboard[ResultColumn.FOLD.value] == ResultColumn.AGGREGATE.value
        ]

        comparison = aggregate_results[
            [ResultColumn.MODEL.value, ResultColumn.IMPUTER_MODEL.value]
        ].copy()

        display_metric = MetricsCalculator.aggregate_display_name(metric_name)

        metric_mean = f"{display_metric} {MetricAggregation.MEAN.value}"
        if metric_mean in aggregate_results.columns:
            comparison[metric_mean] = aggregate_results[metric_mean]

        metric_std = f"{display_metric} {MetricAggregation.STD.value}"
        if metric_std in aggregate_results.columns:
            comparison[metric_std] = aggregate_results[metric_std]

        if metric_mean in comparison.columns:
            direction = MetricsCalculator.get_metric_direction(metric_name)
            ascending = direction == "minimize"
            comparison = comparison.sort_values(metric_mean, ascending=ascending)

        return comparison
