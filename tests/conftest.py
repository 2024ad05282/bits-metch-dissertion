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


def synthetic_trades(cfg, n: int = 400, seed: int = 0, start: str = "2024-01-02", n_days: int = 40):
    """A small table with all 30 published columns plus helpers, for unit tests."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    feats = cfg["features"]
    days = pd.bdate_range(start, periods=n_days)
    trade_date = pd.Series(rng.choice(days, size=n)).sort_values(ignore_index=True)
    df = pd.DataFrame(
        {
            "trade_id": np.arange(n, dtype=np.int64),
            "trade_date": trade_date,
            "settle_date": trade_date + pd.offsets.BDay(1),
            "desk_id": rng.integers(0, 5, n).astype(np.int16),
            "cpty_id": rng.integers(0, 20, n).astype(np.int16),
            "sec_id": rng.integers(0, 50, n).astype(np.int16),
            "notional": rng.lognormal(14, 1, n).astype(np.float32),
        }
    )
    for c in feats["categorical"]:
        levels = cfg["data"]["categories"][c]
        df[c] = pd.Categorical(rng.choice(levels, size=n), categories=levels)
    for c in feats["binary"]:
        df[c] = rng.integers(0, 2, n).astype(np.int8)
    for c in feats["numeric"]:
        vals = rng.gamma(2.0, 2.0, n).astype(np.float32)
        vals[rng.random(n) < 0.05] = np.nan
        df[c] = vals
    failed = (rng.random(n) < 0.1).astype(np.int8)
    reasons = cfg["targets"]["reason_classes"]
    df["failed"] = failed
    df["fail_reason"] = pd.Categorical(
        np.where(failed == 1, rng.choice(reasons, size=n), None), categories=reasons
    )
    df["scenario_mask"] = rng.integers(0, 1024, n).astype(np.int32)
    df["month_idx"] = (df["trade_date"].dt.month - days[0].month + 1).astype(np.int8)
    df["settlement_lag_bd"] = np.int8(1)
    return df


@pytest.fixture
def make_trades(dev_cfg):
    def _make(n: int = 400, seed: int = 0, **kw):
        return synthetic_trades(dev_cfg, n=n, seed=seed, **kw)

    return _make
