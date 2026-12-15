"""Loading the raw, interim and processed data layers."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from settlefail.config import Config

log = logging.getLogger(__name__)

SPLITS = ("train", "val_tune", "val_cal", "test")
LABEL_COLUMNS = ("failed", "fail_reason", "scenario_mask")
HELPER_COLUMNS = ("month_idx", "settlement_lag_bd")


def expected_columns(cfg: Config) -> list[str]:
    """The 30 published columns: 7 ids/dates/size, 20 features, 3 targets."""
    feats = cfg["features"]
    ids = [c for c in feats["forbidden"] if c not in LABEL_COLUMNS]
    return [*ids, *feats["categorical"], *feats["binary"], *feats["numeric"], *LABEL_COLUMNS]


def trade_files(cfg: Config) -> list[Path]:
    files = sorted((cfg.raw_dir / "data" / "trades").glob("trades_*.parquet"))
    if not files:
        raise FileNotFoundError("No trade files in data/raw/data/trades: run `download` first.")
    return files


def load_reference(cfg: Config, name: str) -> pd.DataFrame:
    return pd.read_parquet(cfg.raw_dir / "data" / "reference" / f"{name}.parquet")


def load_raw_trades(cfg: Config) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Concatenate the monthly trade files with fixed category dtypes.

    Returns the table and any category values not listed in ``data.categories`` (those values
    become NaN in the table, and validation fails on them).
    """
    categories: dict[str, list[str]] = cfg["data"]["categories"]
    frames, unexpected = [], {}
    for path in trade_files(cfg):
        df = pd.read_parquet(path)
        for col, allowed in categories.items():
            observed = {str(v) for v in pd.unique(df[col].dropna())}
            extra = observed - set(allowed)
            if extra:
                unexpected.setdefault(col, set()).update(extra)
            if not isinstance(df[col].dtype, pd.CategoricalDtype):
                df[col] = df[col].astype("category")
            df[col] = df[col].cat.set_categories(allowed)
        frames.append(df)
    table = pd.concat(frames, ignore_index=True)
    table = table.sort_values(["trade_date", "trade_id"], kind="stable").reset_index(drop=True)
    log.info(
        "Loaded %d monthly files: %d rows, %.0f MB in memory",
        len(frames),
        len(table),
        table.memory_usage(deep=True).sum() / 1e6,
    )
    return table, {k: sorted(v) for k, v in unexpected.items()}


def interim_path(cfg: Config) -> Path:
    return cfg.interim_dir / "trades.parquet"


def load_interim(cfg: Config, columns: list[str] | None = None) -> pd.DataFrame:
    path = interim_path(cfg)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `build-data` first.")
    return pd.read_parquet(path, columns=columns)


def split_path(cfg: Config, split: str, mode: str | None = None) -> Path:
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}")
    base = cfg.path("processed") / (mode or cfg.mode)
    return base / f"{split}.parquet"


def load_split(
    cfg: Config,
    split: str,
    columns: list[str] | None = None,
    labels: bool = True,
    mode: str | None = None,
) -> pd.DataFrame:
    """Load one processed split. ``labels=False`` drops the label columns (used whenever test
    rows are scored or described before the one-time final evaluation)."""
    path = split_path(cfg, split, mode)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `build-data` first.")
    if columns is not None and not labels:
        columns = [c for c in columns if c not in LABEL_COLUMNS]
    df = pd.read_parquet(path, columns=columns)
    if not labels:
        df = df.drop(columns=[c for c in LABEL_COLUMNS if c in df.columns])
    return df


def load_splits(
    cfg: Config,
    splits: tuple[str, ...] | list[str],
    columns: list[str] | None = None,
    labels: bool = True,
) -> pd.DataFrame:
    """Concatenate several splits with a ``split`` column (categorical)."""
    parts = []
    for s in splits:
        part = load_split(cfg, s, columns=columns, labels=labels)
        part["split"] = s
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    out["split"] = pd.Categorical(out["split"], categories=list(SPLITS))
    return out


def day_codes(dates: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Integer code per row for its day, and the sorted unique days."""
    days = dates.to_numpy().astype("datetime64[D]")
    uniq, codes = np.unique(days, return_inverse=True)
    return codes.astype(np.int32), uniq
