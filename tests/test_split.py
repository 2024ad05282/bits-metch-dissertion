"""Split rules: no overlap, months and gap respected, no test dates in train."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from settlefail.data.calendar import (
    business_day_lag,
    extend_business_days,
    last_business_days,
    month_index,
    to_days,
)
from settlefail.data.load import SPLITS, load_reference, load_split, split_path
from settlefail.data.split import GAP, assign_splits, check_split_integrity, gap_days

COLS = ["trade_id", "trade_date", "settle_date", "month_idx"]


def _real_splits(cfg, mode):
    if not all(split_path(cfg, s, mode).exists() for s in SPLITS):
        pytest.skip(f"processed/{mode} not built")
    return {s: load_split(cfg, s, columns=COLS, mode=mode) for s in SPLITS}


def _calendar(cfg):
    try:
        cal = load_reference(cfg, "calendar")
    except FileNotFoundError:
        pytest.skip("raw calendar not downloaded")
    bdays = np.unique(to_days(cal["trade_date"]))
    return bdays, pd.Period(pd.Timestamp(bdays.min()), freq="M")


@pytest.mark.parametrize("mode", ["full", "dev"])
def test_real_splits_are_clean(full_cfg, mode) -> None:
    splits = _real_splits(full_cfg, mode)
    bdays, first = _calendar(full_cfg)
    assert check_split_integrity(splits, full_cfg, gap_days(full_cfg, bdays, first)) == []
    assert all(len(p) > 0 for p in splits.values()), "every split must exist (also in dev)"


def test_no_test_dates_in_train(full_cfg) -> None:
    splits = _real_splits(full_cfg, "full")
    train_days = set(to_days(splits["train"]["trade_date"]).tolist())
    test_days = set(to_days(splits["test"]["trade_date"]).tolist())
    assert not train_days & test_days
    assert splits["train"]["trade_date"].max() < splits["val_tune"]["trade_date"].min()
    assert splits["val_cal"]["trade_date"].max() < splits["test"]["trade_date"].min()


def test_gap_is_last_five_business_days_of_months_16_and_20(full_cfg) -> None:
    bdays, first = _calendar(full_cfg)
    gap = gap_days(full_cfg, bdays, first)
    assert len(gap) == 10
    months = month_index(gap, first)
    assert sorted(set(months.tolist())) == [16, 20]
    for m in (16, 20):
        assert set(gap[months == m].tolist()) == set(
            last_business_days(bdays, first, m, 5).tolist()
        )
    splits = _real_splits(full_cfg, "full")
    for part in splits.values():
        assert not np.isin(to_days(part["trade_date"]), gap).any()


def test_assign_splits_on_a_synthetic_calendar(dev_cfg) -> None:
    bdays = pd.bdate_range("2024-01-01", "2025-12-31").to_numpy().astype("datetime64[D]")
    first = pd.Period("2024-01", freq="M")
    midx = month_index(bdays, first)
    labels = np.asarray(assign_splits(midx, bdays, dev_cfg, bdays, first))
    assert set(labels[midx <= 16]) == {"train", GAP}
    assert set(labels[(midx >= 17) & (midx <= 18)]) == {"val_tune"}  # no gap between val parts
    assert set(labels[(midx >= 19) & (midx <= 20)]) == {"val_cal", GAP}
    assert set(labels[midx >= 21]) == {"test"}
    assert (labels == GAP).sum() == 10


def test_integrity_check_catches_overlap(dev_cfg, make_trades) -> None:
    df = make_trades(n=60)
    a, b = df.iloc[:40].copy(), df.iloc[30:].copy()
    a["month_idx"], b["month_idx"] = np.int8(1), np.int8(17)
    problems = check_split_integrity(
        {"train": a, "val_tune": b}, dev_cfg, np.array([], "datetime64[D]")
    )
    assert any("more than one split" in p for p in problems)


def test_business_day_lag_and_extension() -> None:
    bdays = to_days(["2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09"])  # Thu Fri Mon Tue
    trade = to_days(["2024-01-04", "2024-01-05", "2024-01-05", "2024-01-09"])
    settle = to_days(["2024-01-04", "2024-01-08", "2024-01-09", "2024-01-10"])
    ext = extend_business_days(bdays, settle)
    assert ext.max() == np.datetime64("2024-01-10")
    assert business_day_lag(trade, settle, ext).tolist() == [0, 1, 2, 1]
