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


def run_experiment(
    cfg: Config, name: str, *, quote_only: bool = False, analysis_only: bool = False
) -> dict:
    """Run one experiment. ``analysis_only``: recompute its tables from the saved predictions
    only (no fit, no API call; ``common.StudyError`` if something is not saved)."""
    if name not in MODULES:
        raise ValueError(f"Unknown experiment {name!r}; choose from {', '.join(MODULES)}")
    from settlefail.experiments import common

    module = import_module(f"settlefail.experiments.{MODULES[name]}")
    cfg = common.experiment_cfg(cfg, name)  # its bootstrap B (D-039)
    if not analysis_only:
        return module.run(cfg, quote_only=quote_only)
    if quote_only:
        raise ValueError("quote_only and analysis_only exclude each other")
    with common.analysis_only():
        return module.run(cfg)
