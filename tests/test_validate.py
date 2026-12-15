"""Label consistency and the validation machinery."""

from __future__ import annotations

import pytest

from settlefail.data.load import SPLITS, load_split, split_path
from settlefail.data.validate import (
    EXPLAINED,
    FAIL,
    PASS,
    DataValidationError,
    checks_frame,
    enforce,
    run_checks,
)


def _status(checks, name):
    return next(c.status for c in checks if c.check == name)


def test_failed_and_fail_reason_consistent_in_processed_data(full_cfg) -> None:
    for mode in ("dev", "full"):
        if not all(split_path(full_cfg, s, mode).exists() for s in SPLITS):
            pytest.skip("processed data not built")
        for s in SPLITS:
            df = load_split(full_cfg, s, columns=["failed", "fail_reason"], mode=mode)
            assert set(df["failed"].unique().tolist()) <= {0, 1}
            assert (df["fail_reason"].isna() == (df["failed"] == 0)).all(), f"{mode}/{s}"
            classes = set(full_cfg["targets"]["reason_classes"])
            assert set(df["fail_reason"].dropna().astype(str).unique()) <= classes


def test_run_checks_flags_inconsistent_labels(dev_cfg, make_trades) -> None:
    df = make_trades()
    checks = run_checks(df, dev_cfg, {}, n_business_days=40, off_calendar_settle=0)
    assert _status(checks, "fail_reason_null_iff_not_failed") == PASS
    bad = df.copy()
    idx = bad.index[bad["failed"] == 1][0]
    bad.loc[idx, "failed"] = 0  # a non-failed trade that still has a reason
    checks = run_checks(bad, dev_cfg, {}, n_business_days=40, off_calendar_settle=0)
    assert _status(checks, "fail_reason_null_iff_not_failed") == FAIL


def test_unexpected_category_fails(dev_cfg, make_trades) -> None:
    checks = run_checks(
        make_trades(),
        dev_cfg,
        {"cpty_type": ["pension_fund"]},
        n_business_days=40,
        off_calendar_settle=0,
    )
    assert _status(checks, "category_values_cpty_type") == FAIL


def test_enforce_raises_unless_explained(dev_cfg, make_trades) -> None:
    checks = run_checks(make_trades(), dev_cfg, {"cpty_type": ["x"]}, 40, 0)
    with pytest.raises(DataValidationError):
        enforce(checks_frame(checks, []))
    failing = [c.check for c in checks if c.status == FAIL]
    frame = checks_frame(checks, failing)
    assert (frame.loc[frame["check"].isin(failing), "status"] == EXPLAINED).all()
    enforce(frame)  # no exception once every failure is explained
