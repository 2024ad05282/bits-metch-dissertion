"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def dev_cfg():
    from settlefail.config import load_config

    return load_config(ROOT / "configs" / "dev.yaml")


@pytest.fixture(scope="session")
def full_cfg():
    from settlefail.config import load_config

    return load_config(ROOT / "configs" / "full.yaml")
