import numpy as np
import pandas as pd

from typing import Dict, Optional, Any

from sklearn.preprocessing import LabelEncoder

from mlimputer.preprocessing.abstract import AbstractEncoder
from mlimputer.utils.logging import logger


class AutoLabelEncoder(AbstractEncoder):
    """Automatic label encoder for categorical features with unknown value handling.

    Every categorical column gets an integer code per category plus one
    reserved code (``unknown_value``) that absorbs missing values and
    categories that were not present at fit time.

    Categories are compared by their string form, so object columns holding
    non-string or mixed values (``1``, ``"a"``, ``2.5``) are encoded
    consistently instead of failing; ``inverse_transform`` therefore returns
    strings.
    """

    def __init__(self, unknown_value: str = "Unknown"):
        """Initialize AutoLabelEncoder."""
        super().__init__()
        self._label_encoders: Dict[str, LabelEncoder] = {}
        self._unknown_value = unknown_value
        self._unknown_indices: Dict[str, int] = {}
        self._categorical_columns: list = []
        # column -> {category (as str) -> integer code}
        self._mappings: Dict[str, Dict[str, int]] = {}

    def __setstate__(self, state: Dict[str, Any]) -> None:
        # Encoders pickled by older releases lack the lookup tables; rebuild them.
        self.__dict__.update(state)
        if "_mappings" not in state:
            self._mappings = {
                col: {str(cls): idx for idx, cls in enumerate(le.classes_)}
                for col, le in self._label_encoders.items()
            }

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "AutoLabelEncoder":
        """Fit label encoders for each categorical column only."""
        super().fit(X, y)

        # Reset per-column state so refitting never keeps stale columns.
        self._label_encoders = {}
        self._unknown_indices = {}
        self._mappings = {}

        self._categorical_columns = X.select_dtypes(
            include=["object", "category", "string"], exclude=["datetime64", "timedelta64"]
        ).columns.tolist()

        if not self._categorical_columns:
            logger.debug("No categorical columns found to encode")
            return self

        logger.debug(f"Found {len(self._categorical_columns)} categorical columns to encode")

        for col in self._categorical_columns:
            # Normalised to str so mixed-type columns sort consistently.
            unique_values = {str(v) for v in pd.unique(X[col].dropna())}
            unique_values.add(self._unknown_value)

            le = LabelEncoder()
            le.fit(sorted(unique_values))

            self._label_encoders[col] = le
            self._mappings[col] = {str(cls): idx for idx, cls in enumerate(le.classes_)}
            self._unknown_indices[col] = self._mappings[col][self._unknown_value]

            logger.debug(
                f"Fitted label encoder for column '{col}' with "
                f"{len(unique_values) - 1} unique values"
            )

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform categorical features to numerical values.

        Unseen categories at transform time are mapped to the reserved
        unknown index. This is potentially out-of-distribution for the
        downstream model — a warning is emitted listing the affected
        column(s) and a count of unseen values so callers can detect drift.
        """
        self._validate_fitted()
        X_encoded = X.copy()

        for col in self._categorical_columns:
            if col not in X.columns:
                logger.warning(f"Column '{col}' not found in input DataFrame")
                continue

            mapping = self._mappings[col]
            unknown_idx = self._unknown_indices[col]

            # Vectorised encoding; missing values get code -1.
            codes, uniques = pd.factorize(X[col])
            lookup = np.fromiter(
                (mapping.get(str(value), -1) for value in uniques),
                dtype=np.int64,
                count=len(uniques),
            )

            encoded = np.full(len(codes), unknown_idx, dtype=np.int64)
            observed = codes >= 0
            if observed.any():
                encoded[observed] = lookup[codes[observed]]

            # Unseen categories (not NaN) signal feature drift.
            unseen_rows = encoded == -1
            if unseen_rows.any():
                sample = [uniques[i] for i in np.flatnonzero(lookup == -1)[:5]]
                logger.warning(
                    f"Column '{col}': {int(unseen_rows.sum())} value(s) outside the fitted "
                    f"category set were encoded as 'Unknown'. Sample: {sample}"
                )
                encoded[unseen_rows] = unknown_idx

            X_encoded[col] = encoded

        return X_encoded

    def inverse_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Inverse transform numerical values back to categories."""
        self._validate_fitted()
        X_decoded = X.copy()

        for col in self._categorical_columns:
            if col not in X.columns:
                continue

            classes = np.asarray(self._label_encoders[col].classes_, dtype=object)
            # Missing or out-of-range codes decode to the unknown value.
            codes = pd.to_numeric(X[col], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
            valid = ~np.isnan(codes) & (codes >= 0) & (codes < len(classes))

            decoded = np.full(len(codes), self._unknown_value, dtype=object)
            decoded[valid] = classes[codes[valid].astype(np.int64)]
            X_decoded[col] = decoded

        return X_decoded

    def get_encoder_info(self) -> Dict[str, Dict[str, Any]]:
        """Get information about fitted encoders."""
        info = {}
        for col, le in self._label_encoders.items():
            info[col] = {
                "n_classes": len(le.classes_),
                "classes": le.classes_.tolist()[:10],
                "unknown_index": self._unknown_indices[col],
            }
        return info

    def get_categorical_columns(self) -> list:
        """Get list of categorical columns that will be/were encoded."""
        return self._categorical_columns
