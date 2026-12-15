"""Seeding helpers."""

from __future__ import annotations

import os
import random

import numpy as np


def set_global_seed(seed: int) -> np.random.Generator:
    """Seed Python and NumPy global state and return a fresh Generator for local use."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - some libraries still read the legacy global state
    return np.random.default_rng(seed)
