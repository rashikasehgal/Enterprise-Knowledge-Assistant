"""
utils/logger.py

Provides a single, consistently configured logger factory for the whole
project. Every module should obtain its logger via `get_logger(__name__)`
rather than configuring logging ad hoc, so log format and log level stay
consistent across agents, ingestion scripts, and the app entry point.
"""

import logging
import sys
from pathlib import Path

from config import LOG_FILE_PATH, LOG_LEVEL

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_configured = False


def _configure_root_logger() -> None:
    """Configure the root logger once (console + rotating file handler)."""
    global _configured
    if _configured:
        return

    root_logger = logging.getLogger()
    root_logger.setLevel(LOG_LEVEL)

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    try:
        Path(LOG_FILE_PATH).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(LOG_FILE_PATH, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    except OSError:
        # If the file system is not writable (e.g. restricted environment),
        # fall back to console-only logging rather than crashing on import.
        root_logger.warning(
            "Could not attach file log handler at %s; continuing with "
            "console logging only.",
            LOG_FILE_PATH,
        )

    _configured = True


def get_logger(name: str) -> logging.Logger:
    """
    Return a module-level logger configured with the project's standard
    format and handlers.

    Args:
        name: Typically `__name__` of the calling module.

    Returns:
        A configured `logging.Logger` instance.
    """
    _configure_root_logger()
    return logging.getLogger(name)
