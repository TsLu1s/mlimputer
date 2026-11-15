import numpy as np

from sklearn.neighbors import KNeighborsRegressor
from mlimputer.core.base import BaseImputationModel
from mlimputer.utils.logging import logger


class KNNImputation(BaseImputationModel):
    """K-Nearest Neighbors imputation model.

    Parameters
    ----------
    scale_features : bool, default True
        Standardise every feature (zero mean, unit variance, statistics
        learned on the training rows) before measuring distances. Without it
        the neighbours are decided almost entirely by whichever column has
        the largest numeric range. Set to ``False`` to use raw distances.
    """

    def __init__(
        self,
        n_neighbors: int = 5,
        weights: str = "uniform",
        algorithm: str = "auto",
        leaf_size: int = 30,
        p: int = 2,
        scale_features: bool = True,
        **kwargs,
    ):
        super().__init__(
            n_neighbors=n_neighbors,
            weights=weights,
            algorithm=algorithm,
            leaf_size=leaf_size,
            p=p,
            scale_features=scale_features,
            **kwargs,
        )
        self._center = None
        self._scale = None
        self._initialize_model()

    def _estimator_params(self) -> dict:
        """Parameters understood by KNeighborsRegressor (drops our own flag)."""
        return {k: v for k, v in self.model_params.items() if k != "scale_features"}

    def _initialize_model(self) -> None:
        """Initialize KNN model."""
        self.model = KNeighborsRegressor(**self._estimator_params())

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        if self._center is None:
            return X
        return (X - self._center) / self._scale

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNNImputation":
        """Fit the model.

        A column with fewer observed rows than ``n_neighbors`` cannot be
        queried by scikit-learn (it raises at predict time). The neighbour
        count is capped at the number of training rows for that column so
        sparse columns are still imputed; the configured value is untouched.
        """
        params = self._estimator_params()
        requested = params.get("n_neighbors", 5)
        effective = max(1, min(requested, len(X)))
        if effective != requested:
            logger.warning(
                f"KNN: only {len(X)} training row(s) available, using "
                f"n_neighbors={effective} instead of {requested} for this column"
            )
        if effective != self.model.n_neighbors:
            self.model = KNeighborsRegressor(**{**params, "n_neighbors": effective})

        X = np.asarray(X, dtype=np.float64)
        if self.model_params.get("scale_features", True):
            self._center = X.mean(axis=0)
            scale = X.std(axis=0)
            # Constant columns carry no distance information; avoid 0-division.
            scale[scale == 0] = 1.0
            self._scale = scale
        else:
            self._center = self._scale = None

        return super().fit(self._standardize(X), y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        self._validate_is_fitted()
        X = np.asarray(X, dtype=np.float64)
        self._validate_input_shape(X)
        # getattr: models pickled before scaling existed have no statistics.
        if getattr(self, "_center", None) is not None:
            X = (X - self._center) / self._scale
        return self.model.predict(X)
