"""Structlog-backed logging with optional per-seed file tee'ing.

Call ``setup_logging()`` once at the start of an experiment script.
Use ``log_to_seed_dir(seed_dir)`` as a context manager to also tee logs into
``<seed_dir>/logs/train.log`` for the duration of one seed's training.
``MetricTracker`` aggregates running averages over a windowed history.
"""

from __future__ import annotations

import logging
import sys
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict

import colorama
import structlog


@contextmanager
def log_to_seed_dir(seed_dir: Any):
    """Tee structlog/stdlib logs to ``<seed_dir>/logs/train.log``.

    Adds a plain-text FileHandler to the root logger for the duration of the
    training run, then removes it. Console output is unaffected.
    """
    log_path = Path(seed_dir) / "logs" / "train.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )

    root = logging.getLogger()
    root.addHandler(file_handler)
    try:
        yield log_path
    finally:
        root.removeHandler(file_handler)
        file_handler.close()


def setup_logging(level: str = "INFO") -> None:
    """Configure structlog with colored console output via stdlib integration."""
    colorama.init()

    shared_processors = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="%Y-%m-%d %H:%M:%S"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.UnicodeDecoder(),
    ]

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.dev.ConsoleRenderer(colors=True),
        ],
    )

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(formatter)
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper()))


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Get a structlog logger bound to the given name."""
    return structlog.get_logger(name)


class MetricTracker:
    """Tracks and aggregates metrics over a windowed history."""

    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.metrics: Dict[str, deque] = {}
        self.totals: Dict[str, float] = {}
        self.counts: Dict[str, int] = {}

    def update(self, name: str, value: float) -> None:
        if name not in self.metrics:
            self.metrics[name] = deque(maxlen=self.window_size)
            self.totals[name] = 0.0
            self.counts[name] = 0
        self.metrics[name].append(value)
        self.totals[name] += value
        self.counts[name] += 1

    def get_average(self, name: str) -> float:
        if name not in self.metrics or len(self.metrics[name]) == 0:
            return 0.0
        return sum(self.metrics[name]) / len(self.metrics[name])

    def get_total_average(self, name: str) -> float:
        if name not in self.counts or self.counts[name] == 0:
            return 0.0
        return self.totals[name] / self.counts[name]

    def get_latest(self, name: str) -> float:
        if name not in self.metrics or len(self.metrics[name]) == 0:
            return 0.0
        return self.metrics[name][-1]

    def get_all_averages(self) -> Dict[str, float]:
        return {name: self.get_average(name) for name in self.metrics}

    def reset(self) -> None:
        self.metrics.clear()
        self.totals.clear()
        self.counts.clear()
