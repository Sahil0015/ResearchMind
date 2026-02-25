"""
Structured logging configuration for ResearchMind.

Replaces all print() statements with a proper logging hierarchy that supports:
  - Severity levels (DEBUG, INFO, WARNING, ERROR)
  - Contextual metadata (module, timestamp)
  - Optional file-based logging for production
  - Filtering by module name (e.g. researchmind.retrieval)
"""

import logging
import sys
from typing import Optional


def setup_logger(
    name: str = "researchmind",
    level: int = logging.INFO,
    log_file: Optional[str] = None,
) -> logging.Logger:
    """
    Create a structured logger with consistent formatting.

    Args:
        name: Hierarchical logger name (e.g. 'researchmind.retrieval.embedding')
        level: Logging severity threshold
        log_file: Optional file path for persistent log output

    Returns:
        Configured logging.Logger instance
    """
    logger = logging.getLogger(name)

    # Avoid duplicate handlers on repeated calls
    if logger.handlers:
        return logger

    logger.setLevel(level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler (optional — useful for production debugging)
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger
