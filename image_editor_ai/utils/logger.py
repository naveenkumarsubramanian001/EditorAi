from __future__ import annotations

import logging
import os
from logging import Logger


def configure_logging(log_level: str = "INFO", log_file: str | None = None) -> Logger:
    """Configure process-wide logging and return the package logger."""

    level = getattr(logging, log_level.upper(), logging.INFO)
    logger = logging.getLogger("image_editor_ai")
    logger.setLevel(level)

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger


def get_logger(name: str) -> Logger:
    return logging.getLogger(f"image_editor_ai.{name}")
