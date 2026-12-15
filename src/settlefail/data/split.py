"""Phase 1, layer 3: assign splits by trade month, with the 5-business-day gap.

Gap rule (decisions.md D-010): drop the last ``gap_business_days`` business days of the last
train month (16) and of the last validation month (20). This reproduces the dataset's published
split sizes exactly. There is no gap between val_tune and val_cal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from settlefail.config import Config
from settlefail.data.calendar import last_business_days, to_days
from settlefail.data.load import SPLITS

GAP = "gap"


def split_months(cfg: Config) -> dict[str, tuple[int, int]]:
    s = cfg["split"]
    return {
        "train": tuple(s["train_months"]),
        "val_tune": tuple(s["val_tune_months"]),
        "val_cal": tuple(s["val_cal_months"]),
        "test": tuple(s["test_months"]),
    }


def gap_days(cfg: Config, bdays: np.ndarray, first_month: pd.Period) -> np.ndarray:
    """Business days dropped as gaps: the last k days of the train end and validation end months."""
    k = int(cfg["split"]["gap_business_days"])
    months = split_months(cfg)
    ends = [months["train"][1], months["val_cal"][1]]
    return np.concatenate([last_business_days(bdays, first_month, m, k) for m in ends])


def assign_splits(
    month_idx: np.ndarray,
    trade_days: np.ndarray,
    cfg: Config,
    bdays: np.ndarray,
    first_month: pd.Period,
) -> pd.Categorical:
    """Split label per row: train / val_tune / val_cal / test, or ``gap`` for dropped rows."""
    labels = np.full(month_idx.shape, GAP, dtype=object)
    for name, (lo, hi) in split_months(cfg).items():
        labels[(month_idx >= lo) & (month_idx <= hi)] = name
    labels[np.isin(trade_days, gap_days(cfg, bdays, first_month))] = GAP
    return pd.Categorical(labels, categories=[*SPLITS, GAP])


def split_summary(df: pd.DataFrame, split_col: str, reason_classes: list[str]) -> pd.DataFrame:
    """Rows, fails, fail rate, reason mix and date range per split."""
    rows = []
    for name, part in df.groupby(split_col, observed=True, sort=False):
        fails = int(part["failed"].sum())
        reasons = part.loc[part["failed"] == 1, "fail_reason"].value_counts(normalize=True)
        row = {
            "split": name,
            "rows": len(part),
            "fails": fails,
            "fail_rate": fails / len(part) if len(part) else np.nan,
            "months": f"{int(part['month_idx'].min())}-{int(part['month_idx'].max())}",
            "trade_date_min": part["trade_date"].min().strftime("%Y-%m-%d"),
            "trade_date_max": part["trade_date"].max().strftime("%Y-%m-%d"),
            "settle_date_min": part["settle_date"].min().strftime("%Y-%m-%d"),
            "settle_date_max": part["settle_date"].max().strftime("%Y-%m-%d"),
            "business_days": int(part["trade_date"].nunique()),
        }
        for r in reason_classes:
            row[f"share_{r}"] = float(reasons.get(r, 0.0))
        rows.append(row)
    order = {s: i for i, s in enumerate([*SPLITS, GAP])}
    return (
        pd.DataFrame(rows).sort_values("split", key=lambda s: s.map(order)).reset_index(drop=True)
    )


def check_split_integrity(
    splits: dict[str, pd.DataFrame], cfg: Config, gap: np.ndarray
) -> list[str]:
    """Return a list of problems (empty = OK): overlap, month ranges, gap days, label timing."""
    problems: list[str] = []
    months = split_months(cfg)
    present = {k: v for k, v in splits.items() if len(v)}
    for name, part in present.items():
        lo, hi = months[name]
        if part["month_idx"].min() < lo or part["month_idx"].max() > hi:
            problems.append(f"{name}: months outside [{lo}, {hi}]")
        if np.isin(to_days(part["trade_date"]), gap).any():
            problems.append(f"{name}: contains gap days")
    all_ids = np.concatenate([p["trade_id"].to_numpy() for p in present.values()])
    if not pd.Index(all_ids).is_unique:
        problems.append("a trade_id appears in more than one split")
    order = [s for s in SPLITS if s in present]
    for a, b in zip(order, order[1:], strict=False):
        if present[a]["trade_date"].max() >= present[b]["trade_date"].min():
            problems.append(f"{a} overlaps {b} in time")
    if "train" in present and "test" in present:
        train_days = set(to_days(present["train"]["trade_date"]).tolist())
        if train_days & set(to_days(present["test"]["trade_date"]).tolist()):
            problems.append("test trade dates appear in train")
    # labels must be known (settled) before the next period starts
    for earlier, later in (("train", "val_tune"), ("val_cal", "test")):
        if earlier in present and later in present:
            if present[earlier]["settle_date"].max() >= present[later]["trade_date"].min():
                problems.append(f"a {earlier} label is not known before {later} starts")
    return problems
