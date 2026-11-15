import pandas as pd

from mlimputer.utils.constants import ProblemType

# Integer targets with at most this many distinct values are classification labels.
CLASSIFICATION_MAX_CARDINALITY = 20


def detect_problem_type(y: pd.Series) -> ProblemType:
    """Infer the ML problem type from a target Series.

    Single source of truth shared by ``Evaluator`` and ``CrossValidator`` so
    auto-detection can never diverge between the two entry points.

    Rules
    -----
    * float dtype                      -> regression
    * object / string / category dtype -> binary if 2 classes else multiclass
    * integer/boolean dtype            -> binary if 2 classes, multiclass if
      ``<= CLASSIFICATION_MAX_CARDINALITY`` classes, else regression
    """
    n_unique = y.nunique()
    dtype = y.dtype

    if pd.api.types.is_float_dtype(dtype):
        return ProblemType.REGRESSION

    if (
        pd.api.types.is_object_dtype(dtype)
        or pd.api.types.is_string_dtype(dtype)
        or isinstance(dtype, pd.CategoricalDtype)
    ):
        return (
            ProblemType.BINARY_CLASSIFICATION
            if n_unique == 2
            else ProblemType.MULTICLASS_CLASSIFICATION
        )

    # Integer / boolean numeric target.
    if n_unique == 2:
        return ProblemType.BINARY_CLASSIFICATION
    if n_unique <= CLASSIFICATION_MAX_CARDINALITY:
        return ProblemType.MULTICLASS_CLASSIFICATION
    return ProblemType.REGRESSION
