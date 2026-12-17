"""Phase 10 TabPFN-vs-XGBoost study experiments (``experiment <name>``; see ``common``)."""

from __future__ import annotations

from importlib import import_module

from settlefail.config import Config

MODULES = {
    "learning-curve": "learning_curve",
    "failure-rate": "failure_rate",
    "cold-start": "cold_start",
    "drift": "drift",
    "context-selection": "context_selection",
    "calibration": "calibration",
}
# cheapest first; context selection reuses the learning-curve and sweep jobs, so it comes last
ORDER = (
    "calibration",
    "drift",
    "failure-rate",
    "cold-start",
    "learning-curve",
    "context-selection",
)


def run_experiment(cfg: Config, name: str, *, quote_only: bool = False) -> dict:
    if name not in MODULES:
        raise ValueError(f"Unknown experiment {name!r}; choose from {', '.join(MODULES)}")
    module = import_module(f"settlefail.experiments.{MODULES[name]}")
    return module.run(cfg, quote_only=quote_only)
