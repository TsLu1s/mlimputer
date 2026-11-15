import pickle
import json
import platform
import joblib
from pathlib import Path
from typing import Any, Optional, Dict, Union
from datetime import datetime
from mlimputer.utils.exceptions import SerializationError
from mlimputer.utils.logging import logger


def _package_version() -> str:
    # Imported lazily: mlimputer/__init__ imports this package's modules.
    from mlimputer import __version__

    return __version__


class ModelSerializer:
    """Handle model serialization and deserialization.

    Security note: the ``pickle`` and ``joblib`` formats execute code while
    loading. Only load files you created yourself or received from a source
    you trust.
    """

    SUPPORTED_FORMATS = ["pickle", "joblib", "json"]

    @staticmethod
    def save(
        obj: Any,
        filepath: Union[str, Path],
        format: str = "joblib",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Save object to file.

        When ``metadata`` is given it is written next to the object as
        ``<name>.meta.json``, together with the save timestamp, the format
        and the MLimputer / Python versions that produced the file. The
        caller's dict is not modified.
        """
        filepath = Path(filepath)

        if format not in ModelSerializer.SUPPORTED_FORMATS:
            raise SerializationError(f"Unsupported format: {format}")

        try:
            filepath.parent.mkdir(parents=True, exist_ok=True)

            if format == "pickle":
                with open(filepath, "wb") as f:
                    pickle.dump(obj, f)
            elif format == "joblib":
                joblib.dump(obj, filepath)
            elif format == "json":
                with open(filepath, "w") as f:
                    json.dump(obj, f, indent=2, default=str)

            if metadata:
                sidecar = dict(metadata)
                sidecar["save_timestamp"] = datetime.now().isoformat()
                sidecar["format"] = format
                sidecar.setdefault("mlimputer_version", _package_version())
                sidecar.setdefault("python_version", platform.python_version())
                metadata_path = filepath.with_suffix(".meta.json")
                with open(metadata_path, "w") as f:
                    json.dump(sidecar, f, indent=2, default=str)

        except Exception as e:
            raise SerializationError(f"Failed to save object: {str(e)}") from e

    @staticmethod
    def load(filepath: Union[str, Path], format: str = "joblib") -> Any:
        """Load object from file.

        ``pickle`` / ``joblib`` files can run arbitrary code on load — only
        open files from a trusted source.
        """
        filepath = Path(filepath)

        if not filepath.exists():
            raise SerializationError(f"File not found: {filepath}")

        if format not in ModelSerializer.SUPPORTED_FORMATS:
            raise SerializationError(f"Unsupported format: {format}")

        try:
            if format == "pickle":
                with open(filepath, "rb") as f:
                    return pickle.load(f)
            elif format == "joblib":
                return joblib.load(filepath)
            elif format == "json":
                with open(filepath, "r") as f:
                    return json.load(f)
        except Exception as e:
            raise SerializationError(f"Failed to load object: {str(e)}") from e

    @staticmethod
    def load_with_metadata(
        filepath: Union[str, Path], format: str = "joblib"
    ) -> tuple[Any, Optional[Dict[str, Any]]]:
        """Load object with its metadata.

        Logs a warning when the sidecar records a different MLimputer version
        than the one doing the loading.
        """
        obj = ModelSerializer.load(filepath, format)

        metadata_path = Path(filepath).with_suffix(".meta.json")
        metadata = None
        if metadata_path.exists():
            try:
                with open(metadata_path, "r") as f:
                    metadata = json.load(f)
            except Exception as e:
                raise SerializationError(f"Failed to read metadata: {str(e)}") from e

            saved_with = metadata.get("mlimputer_version") if isinstance(metadata, dict) else None
            if saved_with and saved_with != _package_version():
                logger.warning(
                    f"'{Path(filepath).name}' was saved with MLimputer {saved_with} and is "
                    f"being loaded with {_package_version()}; re-fit if results look off."
                )

        return obj, metadata
