"""
Utilities for organizing artifacts produced by MLimputer runs.

Fitted imputers, best-model exports, their companion ``.meta.json`` files and
any other run artifacts are grouped under a single timestamped directory so
consecutive runs never overwrite each other::

    mli_outputs/
        run_20260701_084500/
            fitted_imputer.pkl
            best_imputer.joblib
            best_imputer.meta.json
        run_20260701_090113/
            fitted_imputer.pkl
            ...

Typical usage::

    from mlimputer.utils.output import RunOutputManager

    outputs = RunOutputManager()                 # mli_outputs/run_<timestamp>/
    path = outputs.path("fitted_imputer.pkl")    # full path inside that run
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional, Union

DEFAULT_OUTPUT_ROOT = "mli_outputs"
RUN_PREFIX = "run_"
RUN_ID_FORMAT = "%Y%m%d_%H%M%S"

def generate_run_id() -> str:
    """Return a filesystem-safe run identifier derived from the current time.

    The identifier (``YYYYMMDD_HHMMSS``) sorts chronologically and is unique per
    second, which keeps successive runs isolated instead of overwriting one
    another.
    """
    return datetime.now().strftime(RUN_ID_FORMAT)

class RunOutputManager:
    """Resolve artifact paths under a unique per-run output directory.

    Parameters
    ----------
    root:
        Base directory that holds all runs. Defaults to ``mli_outputs`` in the
        current working directory.
    run_id:
        Identifier for this run. When omitted, a timestamp-based id is
        generated so consecutive runs stay isolated.
    create:
        Create the run directory eagerly on construction (default ``True``).
    """

    def __init__(
        self,
        root: Union[str, Path] = DEFAULT_OUTPUT_ROOT,
        run_id: Optional[str] = None,
        create: bool = True,
    ) -> None:
        self.root = Path(root)
        self.run_id = run_id or generate_run_id()
        self.run_dir = self.root / f"{RUN_PREFIX}{self.run_id}"
        if create:
            self.run_dir.mkdir(parents=True, exist_ok=True)

    def path(self, filename: Union[str, Path]) -> Path:
        """Return the full path for ``filename`` inside this run's directory.

        The run directory is (re)created lazily so the returned path is always
        safe to write to.
        """
        self.run_dir.mkdir(parents=True, exist_ok=True)
        return self.run_dir / filename

    def __fspath__(self) -> str:
        # Lets the manager be used wherever a path is accepted.
        return str(self.run_dir)

    def __truediv__(self, filename: Union[str, Path]) -> Path:
        return self.path(filename)

    def __repr__(self) -> str:
        return f"RunOutputManager(run_dir={self.run_dir!s})"










