"""Structured logging utilities for LaunderLab."""

from __future__ import annotations

import logging
from pathlib import Path

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def configure_root_logging(level: int = logging.INFO) -> None:
    """Configure root logging once with a clean console formatter."""
    root = logging.getLogger("launderlab")
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        root.addHandler(handler)
    root.setLevel(level)


def create_job_logger(job_id: str, log_path: Path, level: int = logging.INFO) -> logging.Logger:
    """Create a dedicated file + console logger for a specific job."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger_name = f"launderlab.job.{job_id}"
    logger = logging.getLogger(logger_name)
    logger.setLevel(level)
    logger.propagate = False

    # Avoid duplicating handlers if resumed in the same process.
    for existing in list(logger.handlers):
        logger.removeHandler(existing)
        existing.close()

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logger.addHandler(file_handler)

    return logger


def close_job_logger(logger: logging.Logger) -> None:
    """Flush and close all handlers attached to a job logger."""
    for handler in list(logger.handlers):
        handler.flush()
        handler.close()
        logger.removeHandler(handler)
