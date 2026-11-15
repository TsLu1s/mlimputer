import logging
import sys
import os
from pathlib import Path
from datetime import datetime
from enum import Enum
from typing import Optional, Union
from logging.handlers import RotatingFileHandler


class LogLevel(str, Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class MLImputerLogger:
    """Custom singleton logger for MLImputer.

    Console output goes to stdout at INFO and above; change it with
    ``logger.set_level("WARNING")``. A rotating DEBUG log file is also written
    to ``~/.mlimputer/logs`` (override the folder with the
    ``MLIMPUTER_LOG_DIR`` environment variable, or set
    ``MLIMPUTER_DISABLE_FILE_LOGS=1`` to turn it off). File logging is
    best-effort: if the folder cannot be created or written — read-only home
    directory, container, serverless runtime — the package still imports and
    logs to the console only.
    """

    _instance: Optional["MLImputerLogger"] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if not hasattr(self, "initialized"):
            self.logger = self._setup_logger()
            self.initialized = True

    def _setup_logger(self) -> logging.Logger:
        logger = logging.getLogger("MLimputer")
        logger.setLevel(logging.DEBUG)

        if not logger.handlers:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(logging.INFO)
            console_format = logging.Formatter(" %(name)s - %(levelname)s - %(message)s")
            console_handler.setFormatter(console_format)
            logger.addHandler(console_handler)

            file_handler = self._build_file_handler()
            if file_handler is not None:
                logger.addHandler(file_handler)

        return logger

    @staticmethod
    def _build_file_handler() -> Optional[logging.Handler]:
        """Create the rotating file handler, or None when it is disabled/unavailable."""
        if os.getenv("MLIMPUTER_DISABLE_FILE_LOGS", "").strip().lower() in {"1", "true", "yes"}:
            return None

        try:
            log_dir = Path(os.getenv("MLIMPUTER_LOG_DIR") or Path.home() / ".mlimputer" / "logs")
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file = log_dir / f"mlimputer_{datetime.now():%Y%m%d}.log"

            file_handler = RotatingFileHandler(log_file, maxBytes=5_000_000, backupCount=5)
        except (OSError, RuntimeError):
            # Importing the package must never fail because of logging.
            return None

        file_handler.setLevel(logging.DEBUG)
        file_format = logging.Formatter(
            "%(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s"
        )
        file_handler.setFormatter(file_format)
        return file_handler

    def set_level(self, level: Union[str, int, LogLevel]) -> None:
        """Set the minimum level printed to the console.

        Accepts a name (``"WARNING"``), a ``LogLevel`` or a ``logging``
        constant. The log file, when enabled, keeps recording DEBUG and above.

        >>> from mlimputer import logger
        >>> logger.set_level("WARNING")   # hide INFO progress messages
        """
        if isinstance(level, LogLevel):
            level = level.value
        if isinstance(level, str):
            resolved = logging.getLevelName(level.upper())
            if not isinstance(resolved, int):
                raise ValueError(f"Unknown log level: {level!r}")
            level = resolved

        for handler in self.logger.handlers:
            if isinstance(handler, logging.StreamHandler) and not isinstance(
                handler, logging.FileHandler
            ):
                handler.setLevel(level)

    def debug(self, message: str):
        self.logger.debug(message)

    def info(self, message: str):
        self.logger.info(message)

    def warning(self, message: str):
        self.logger.warning(message)

    def error(self, message: str):
        self.logger.error(message)

    def critical(self, message: str):
        self.logger.critical(message)


logger = MLImputerLogger()
