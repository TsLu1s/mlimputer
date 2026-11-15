import numpy as np
import pandas as pd

from typing import Callable, List, Optional, Literal, Tuple, Union
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.base import BaseEstimator, clone

from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import LabelEncoder
import time

from mlimputer.evaluation.abstract import AbstractValidator, unique_model_names
from mlimputer.utils.constants import (
    ProblemType,
    MetricsComplement,
    EvaluationResult,
    CrossValidationResult,
    CrossValidationConfig,
    FoldStrategy,
)
from mlimputer.evaluation.metrics import MetricsCalculator
from mlimputer.evaluation.detection import detect_problem_type
from mlimputer.utils.logging import logger

import warnings


class CrossValidator(AbstractValidator):
    """Cross-validation implementation"""

    def __init__(self, config: Optional[CrossValidationConfig] = None):
        """
        Initialize cross validator.
        """
        config = config or CrossValidationConfig()
        super().__init__(config)
        self.config: CrossValidationConfig = config
        # (fold, model) pairs that failed, exposed through get_failures().
        self.failures: List[dict] = []
        self._pos_label = None

    def validate(
        self,
        X: pd.DataFrame,
        target: str,
        models: List[BaseEstimator],
        problem_type: Optional[
            Union[
                ProblemType,
                Literal["regression", "binary_classification", "multiclass_classification"],
            ]
        ] = None,
        y: Optional[pd.Series] = None,
        preprocessor: Optional[
            Callable[[pd.DataFrame, pd.DataFrame], Tuple[pd.DataFrame, pd.DataFrame]]
        ] = None,
    ) -> CrossValidationResult:
        """
        Performs cross-validation.

        Parameters
        ----------
        preprocessor : callable, optional
            (X_train, X_val) -> (X_train_processed, X_val_processed). Invoked
            inside each fold AFTER the split, so any fitting (e.g. imputation
            or encoding) is done on train_idx only — preventing leakage into
            the validation fold. If a preprocessor raises, the fold's models
            are skipped and the failure is recorded in self.failures.

        Notes
        -----
        Each fold trains a fresh ``sklearn.base.clone`` of every model, so the
        estimator objects passed in are left unfitted and untouched. Models
        sharing a class name are reported as ``Name_1``, ``Name_2``, ...
        """
        self._validate_inputs(X, target, models, y)

        X_features, y = self._prepare_data(X, target, y)

        if problem_type is not None:
            if isinstance(problem_type, str):
                self._problem_type = ProblemType(problem_type)
            else:
                self._problem_type = problem_type
        else:
            self._problem_type = self._detect_problem_type(y)

        # A fold may hold no positive sample, so the positive class comes from the full target.
        self._pos_label = None
        if self._problem_type == ProblemType.BINARY_CLASSIFICATION:
            labels = np.unique(np.asarray(y))
            self._pos_label = labels[-1] if len(labels) > 0 else None

        splits = self._create_splits(X_features, y)

        model_names = unique_model_names(models)

        results_list = []
        self.failures = []

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)

            for fold_idx, (train_idx, val_idx) in enumerate(splits):
                if self.config.verbose > 0:
                    logger.info(f"Processing fold {fold_idx + 1}/{self.config.n_splits}")

                X_train = X_features.iloc[train_idx].reset_index(drop=True)
                X_val = X_features.iloc[val_idx].reset_index(drop=True)
                y_train = y.iloc[train_idx].reset_index(drop=True)
                y_val = y.iloc[val_idx].reset_index(drop=True)

                # Preprocessing is fitted on the training fold only (no leakage).
                if preprocessor is not None:
                    try:
                        X_train, X_val = preprocessor(X_train, X_val)
                    except Exception as e:
                        logger.error(f"Preprocessor failed at fold {fold_idx + 1}: {e}")
                        self.failures.append(
                            {
                                "fold": fold_idx + 1,
                                "stage": "preprocessor",
                                "model": None,
                                "error": str(e),
                            }
                        )
                        continue

                for model, model_name in zip(models, model_names):
                    if self.config.verbose > 1:
                        logger.debug(f"Training {model_name}...")

                    try:
                        result = self._evaluate_model(
                            model=self._fresh_estimator(model),
                            X_train=X_train,
                            y_train=y_train,
                            X_val=X_val,
                            y_val=y_val,
                            fold=fold_idx + 1,
                            model_name=model_name,
                        )
                        results_list.append(result)
                    except Exception as e:
                        logger.error(f"Error training {model_name}: {str(e)}")
                        self.failures.append(
                            {
                                "fold": fold_idx + 1,
                                "stage": "model_fit",
                                "model": model_name,
                                "error": str(e),
                            }
                        )
                        continue

        self.results = results_list
        self.leaderboard = self._create_leaderboard(results_list)
        self._is_validated = True

        return self._create_cv_result(model_names, results_list)

    def get_failures(self) -> List[dict]:
        """Return per-fold failures collected during the last validate() run."""
        return list(self.failures)

    def _detect_problem_type(self, y: pd.Series) -> ProblemType:
        """Detect problem type from target variable (shared detector)."""
        return detect_problem_type(y)

    @staticmethod
    def _fresh_estimator(model: BaseEstimator) -> BaseEstimator:
        """Unfitted copy of ``model`` for one fold.

        Falls back to the instance itself for objects that do not implement
        the scikit-learn cloning protocol.
        """
        try:
            return clone(model)
        except Exception:  # noqa: BLE001 - any non-clonable estimator
            return model

    def _create_splits(self, X: pd.DataFrame, y: pd.Series, **kwargs) -> List[tuple]:
        """
        Create cross-validation splits.

        Classification targets get stratified folds (class ratios preserved
        in every fold) unless ``fold_strategy`` is KFOLD; regression always
        uses plain K-fold.
        """
        # random_state is only meaningful (and only accepted) when shuffling
        random_state = self.config.random_state if self.config.shuffle else None

        stratify = (
            self._problem_type != ProblemType.REGRESSION
            and self.config.fold_strategy != FoldStrategy.KFOLD
        )
        if stratify:
            splitter = StratifiedKFold(
                n_splits=self.config.n_splits,
                shuffle=self.config.shuffle,
                random_state=random_state,
            )
            try:
                return list(splitter.split(X, y))
            except ValueError as e:
                logger.warning(f"Stratified folds not possible ({e}); falling back to K-fold")

        splitter = KFold(
            n_splits=self.config.n_splits,
            shuffle=self.config.shuffle,
            random_state=random_state,
        )
        return list(splitter.split(X))

    def cross_validate(self, *args, **kwargs):
        """Alias for validate method (backward compatibility)."""
        return self.validate(*args, **kwargs)

    def _evaluate_model(
        self,
        model: BaseEstimator,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        fold: Optional[int] = None,
        model_name: Optional[str] = None,
    ) -> EvaluationResult:
        """Evaluate a single model on a train/validation split."""
        model_name = model_name or model.__class__.__name__

        start_time = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - start_time

        start_time = time.time()
        y_pred = model.predict(X_val)
        prediction_time = time.time() - start_time

        if self._problem_type == ProblemType.REGRESSION:
            metrics_result = MetricsCalculator.calculate_regression_metrics(y_val, y_pred)
        elif self._problem_type == ProblemType.BINARY_CLASSIFICATION:
            metrics_result = MetricsCalculator.calculate_binary_metrics(
                y_val, y_pred, pos_label=self._pos_label
            )
        else:  # MULTICLASS_CLASSIFICATION
            metrics_result = MetricsCalculator.calculate_multiclass_metrics(y_val, y_pred)

        # Keep only the leaderboard metrics, under their abbreviated keys.
        abbreviated_metrics = {}
        for key, value in metrics_result.metrics.items():
            abbreviated_key = MetricsCalculator.to_abbreviation(key)
            if abbreviated_key in MetricsCalculator._AGGREGATE_UPPERCASE:
                abbreviated_metrics[abbreviated_key] = value

        return EvaluationResult(
            model_name=model_name,
            metrics=abbreviated_metrics,
            fold=fold,
            train_samples=len(X_train),
            validation_samples=len(X_val),
            training_time=training_time,
            prediction_time=prediction_time,
        )

    def _create_leaderboard(self, results: List[EvaluationResult]) -> pd.DataFrame:
        """Create leaderboard DataFrame from results."""
        rows = []
        for result in results:
            row = {
                "Model": result.model_name,
                "Fold": result.fold,
                "Train Samples": result.train_samples,
                "Validation Samples": result.validation_samples,
                "Training Time": result.training_time,
                "Prediction Time": result.prediction_time,
            }
            row.update(result.metrics)
            rows.append(row)

        leaderboard = pd.DataFrame(rows)

        if not leaderboard.empty:
            leaderboard = self._add_aggregate_metrics(leaderboard)

            primary_metric = MetricsCalculator.get_primary_metric(self._problem_type)
            abbreviated_metric = MetricsCalculator.to_abbreviation(primary_metric)

            if abbreviated_metric in leaderboard.columns:
                direction = MetricsCalculator.get_metric_direction(primary_metric)
                ascending = direction == MetricsComplement.MINIMIZE.value

                leaderboard = leaderboard.sort_values(
                    by=["Fold", abbreviated_metric], ascending=[True, ascending]
                )

        return leaderboard

    def _add_aggregate_metrics(self, leaderboard: pd.DataFrame) -> pd.DataFrame:
        """Add aggregate metrics to leaderboard and return modified DataFrame."""
        metric_columns = leaderboard.select_dtypes(include=[np.number]).columns
        metric_columns = metric_columns.drop(
            ["Fold", "Train Samples", "Validation Samples"], errors="ignore"
        )

        aggregated_rows = []
        for model_name in leaderboard["Model"].unique():
            model_results = leaderboard[leaderboard["Model"] == model_name]

            agg_row = {"Model": model_name, "Fold": "Aggregate"}

            for metric in metric_columns:
                display_name = (
                    metric.upper()
                    if metric
                    in ["mae", "mse", "rmse", "r2", "mape", "accuracy", "precision", "recall", "f1"]
                    else metric
                )
                agg_row[f"{display_name} Mean"] = model_results[metric].mean()
                # Sample std across folds (NaN when only one fold completed).
                agg_row[f"{display_name} Std"] = model_results[metric].std()

            aggregated_rows.append(agg_row)

        agg_df = pd.DataFrame(aggregated_rows)
        return pd.concat([leaderboard, agg_df], ignore_index=True)

    def _create_cv_result(
        self, model_names: List[str], results: List[EvaluationResult]
    ) -> CrossValidationResult:
        """Create CrossValidationResult object."""
        return CrossValidationResult(
            model_name=", ".join(model_names) if model_names else "Unknown",
            strategy=self.config.strategy.value,
            n_folds=self.config.n_splits,
            fold_results=results,
            mean_metrics=self._calculate_mean_metrics(results),
            std_metrics=self._calculate_std_metrics(results),
            best_fold=self._get_best_fold(results),
            worst_fold=self._get_worst_fold(results),
            total_time=sum(r.training_time + r.prediction_time for r in results),
        )

    def _prepare_data(
        self, X: pd.DataFrame, target: str, y: Optional[pd.Series]
    ) -> tuple[pd.DataFrame, pd.Series]:
        """
        Prepare features and target, ensuring target column is removed from features.
        """
        if y is None:
            if target not in X.columns:
                raise ValueError(f"Target column '{target}' must be in X when y is not provided")
            y = X[target].copy()
            X_features = X.drop(columns=[target])
        else:
            # Never let the target leak into the features.
            if target in X.columns:
                X_features = X.drop(columns=[target])
            else:
                X_features = X.copy()

        if target in X_features.columns:
            X_features = X_features.drop(columns=[target])
            logger.warning(
                f"Target column '{target}' was found in features and removed to prevent contamination"
            )

        n_missing = int(y.isna().sum())
        if n_missing:
            raise ValueError(
                f"Target column '{target}' contains {n_missing} missing value(s). "
                f"Drop or fill those rows before validation."
            )

        if (
            pd.api.types.is_object_dtype(y)
            or pd.api.types.is_string_dtype(y)
            or isinstance(y.dtype, pd.CategoricalDtype)
        ):
            le = LabelEncoder()
            y = pd.Series(le.fit_transform(np.asarray(y)), index=y.index)

        return X_features, y


def cross_validation(
    X: pd.DataFrame,
    target: str,
    n_splits: int = 5,
    models: Optional[List[BaseEstimator]] = None,
) -> pd.DataFrame:
    """
    Legacy cross-validation function for backward compatibility.
    """
    config = CrossValidationConfig(n_splits=n_splits)
    validator = CrossValidator(config)
    validator.validate(X, target, models or [])
    return validator.get_leaderboard()
