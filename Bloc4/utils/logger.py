"""Journalisation simple du projet."""

from __future__ import annotations

import logging
from pathlib import Path

from config import LOG_DIR


def get_logger(name: str = "bloc4") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)

    Path(LOG_DIR).mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(LOG_DIR / "bloc4.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger
