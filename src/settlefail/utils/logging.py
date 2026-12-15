"""Logging setup. Library code logs; it never prints."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_NOISY = (
    "matplotlib",
    "urllib3",
    "httpx",
    "httpx2",
    "httpcore",
    "httpcore2",
    "fsspec",
    "PIL",
    "numba",
    "filelock",
    "huggingface_hub",
    "optuna",
    "shap",
)


def _utf8_streams() -> None:
    """Make console streams UTF-8 so symbols like 'Cramér' or '≥' never crash a Windows run."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError, OSError):
            pass


def setup_logging(level: int = logging.INFO) -> None:
    """Attach one console handler to the root logger (idempotent)."""
    _utf8_streams()
    root = logging.getLogger()
    if not any(getattr(h, "_settlefail_console", False) for h in root.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(FORMAT, "%H:%M:%S"))
        handler._settlefail_console = True  # type: ignore[attr-defined]
        root.addHandler(handler)
    root.setLevel(level)
    for name in _NOISY:
        logging.getLogger(name).setLevel(logging.WARNING)


def add_file_handler(path: Path) -> logging.Handler:
    """Also write all log records to ``path`` (UTF-8). Returns the handler for later removal."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter(FORMAT))
    logging.getLogger().addHandler(handler)
    return handler


def remove_handler(handler: logging.Handler) -> None:
    logging.getLogger().removeHandler(handler)
    handler.close()
