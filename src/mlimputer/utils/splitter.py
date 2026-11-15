from typing import Tuple, List, Union, Optional, Dict
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


class DataSplitter:
    """
    Flexible data splitter with automatic index resetting.
    Handles train/val/test splits and multiple datasets.
    """

    def __init__(self, random_state: int = 42):
        """Initialize splitter with random state for reproducibility."""
        self.random_state = random_state

    def split(
        self,
        *arrays,
        test_size: float = 0.2,
        val_size: Optional[float] = None,
        stratify: Optional[np.ndarray] = None,
        shuffle: bool = True,
    ) -> Union[Tuple, List]:
        """
        Split arrays into train/val/test sets with automatic index reset.

        Args:
            *arrays: Arrays to split (X, y) or just (X)
            test_size: Test set proportion (0-1)
            val_size: Validation set proportion (0-1) of the FULL data.
                If None, returns train/test only
            stratify: Array for stratified splitting (typically y for classification)
            shuffle: Whether to shuffle before splitting

        Returns:
            - If val_size is None: (X_train, X_test) or (X_train, X_test, y_train, y_test)
            - If val_size provided: (X_train, X_val, X_test) or (X_train, X_val, X_test, y_train, y_val, y_test)

        Examples:
            >>> splitter = DataSplitter(random_state=42)
            >>>
            >>> # Simple train/test
            >>> X_train, X_test, y_train, y_test = splitter.split(X, y, test_size=0.2)
            >>>
            >>> # Train/val/test
            >>> X_train, X_val, X_test, y_train, y_val, y_test = splitter.split(
            ...     X, y, test_size=0.2, val_size=0.2
            ... )
        """
        if not arrays:
            raise ValueError("At least one array is required to split")

        # random_state only applies when shuffling
        seed = self.random_state if shuffle else None

        if val_size is None:
            results = train_test_split(
                *arrays,
                test_size=test_size,
                stratify=stratify,
                shuffle=shuffle,
                random_state=seed,
            )
        else:
            if not (0 < test_size < 1 and 0 < val_size < 1 and test_size + val_size < 1):
                raise ValueError(
                    "test_size and val_size must each be in (0, 1) and sum to less than 1 "
                    f"so some data is left for training; got test_size={test_size}, "
                    f"val_size={val_size}"
                )

            # First split: train+val vs test. The stratify labels are split with the
            # data so they stay aligned with their rows.
            n_arrays = len(arrays)
            to_split = list(arrays)
            if stratify is not None:
                to_split.append(np.asarray(stratify))

            temp_results = train_test_split(
                *to_split,
                test_size=test_size,
                stratify=stratify,
                shuffle=shuffle,
                random_state=seed,
            )

            # train_test_split returns interleaved pairs: [a_train, a_test, b_train, b_test, ...]
            train_val_arrays = [temp_results[i * 2] for i in range(n_arrays)]
            test_arrays = [temp_results[i * 2 + 1] for i in range(n_arrays)]
            stratify_val = temp_results[n_arrays * 2] if stratify is not None else None

            # Second split: train vs val
            val_ratio = val_size / (1 - test_size)

            val_results = train_test_split(
                *train_val_arrays,
                test_size=val_ratio,
                stratify=stratify_val,
                shuffle=shuffle,
                random_state=None if seed is None else seed + 1,
            )

            # val_results is also interleaved: [a_train, a_val, b_train, b_val, ...]
            train_arrays = [val_results[i * 2] for i in range(n_arrays)]
            val_arrays = [val_results[i * 2 + 1] for i in range(n_arrays)]

            results = []
            for i in range(n_arrays):
                results.extend([train_arrays[i], val_arrays[i], test_arrays[i]])

        return self._reset_indices(results)

    def split_multiple(
        self,
        datasets: Dict[str, Tuple[pd.DataFrame, pd.Series]],
        test_size: float = 0.2,
        val_size: Optional[float] = None,
    ) -> Dict[str, Dict[str, Union[pd.DataFrame, pd.Series]]]:
        """
        Split multiple datasets at once.

        Returns:
            Dictionary with structure:
            {
                'dataset_name': {
                    'X_train': DataFrame,
                    'X_val': DataFrame (if val_size),
                    'X_test': DataFrame,
                    'y_train': Series,
                    'y_val': Series (if val_size),
                    'y_test': Series
                }
            }
        """
        results = {}

        for name, (X, y) in datasets.items():
            if val_size is None:
                X_train, X_test, y_train, y_test = self.split(X, y, test_size=test_size)
                results[name] = {
                    "X_train": X_train,
                    "X_test": X_test,
                    "y_train": y_train,
                    "y_test": y_test,
                }
            else:
                X_train, X_val, X_test, y_train, y_val, y_test = self.split(
                    X, y, test_size=test_size, val_size=val_size
                )
                results[name] = {
                    "X_train": X_train,
                    "X_val": X_val,
                    "X_test": X_test,
                    "y_train": y_train,
                    "y_val": y_val,
                    "y_test": y_test,
                }

        return results

    def quick_split(
        self, X: pd.DataFrame, y: Optional[pd.Series] = None, test_size: float = 0.2
    ) -> Union[
        Tuple[pd.DataFrame, pd.DataFrame], Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]
    ]:
        """
        Quick train/test split with sensible defaults.

        Returns:
            (X_train, X_test) if y is None
            (X_train, X_test, y_train, y_test) if y provided
        """
        if y is None:
            return self.split(X, test_size=test_size)
        return self.split(X, y, test_size=test_size)

    @staticmethod
    def _reset_indices(arrays: List) -> List:
        """Reset indices for all arrays."""
        reset_arrays = []
        for arr in arrays:
            if hasattr(arr, "reset_index"):
                reset_arrays.append(arr.reset_index(drop=True))
            else:
                reset_arrays.append(arr)
        return reset_arrays


# Convenience function (backward compatibility)
def adjusted_train_test_split(*arrays, **options):
    """Train test split with automatic index reset.

    Accepts ``test_size`` (default 0.25), ``random_state`` (default 42),
    ``val_size``, ``stratify`` and ``shuffle``; anything else is rejected
    rather than silently ignored.
    """
    options = dict(options)
    splitter = DataSplitter(random_state=options.pop("random_state", 42))
    test_size = options.pop("test_size", 0.25)
    allowed = {"val_size", "stratify", "shuffle"}
    unexpected = sorted(set(options) - allowed)
    if unexpected:
        raise TypeError(f"Unexpected option(s) for adjusted_train_test_split: {unexpected}")
    return splitter.split(*arrays, test_size=test_size, **options)
