"""Tests for the Phase 3 EDA: rate tables, buckets, counterparty views, the realism template
and an end-to-end smoke test on synthetic splits."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from settlefail.audit.stats_tests import proportion_diff_ci
from settlefail.config import Config
from settlefail.data.load import LABEL_COLUMNS, SPLITS, split_path
from settlefail.eda.eda import (
    _nice_ticks,
    counterparty_tables,
    flag_table,
    group_rates,
    load_eda_data,
    run_eda,
    volatility_table,
)
from settlefail.eda.realism import PUBLIC_COLUMNS, realism_template
from settlefail.evaluation.report import build_eda_report
from settlefail.features.preprocess import FeatureSpec

CLASSES = ["ssi_problem", "shortfall", "unmatched", "other"]


def _toy() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "g": ["a"] * 4 + ["b"] * 3,
            "failed": [1, 1, 0, 0, 0, 0, 0],
            "fail_reason": ["shortfall", "other", None, None, None, None, None],
        }
    )


def test_group_rates_counts_shares_and_groups_without_fails():
    g = group_rates(_toy(), "g", CLASSES).set_index("g")
    assert (g.loc["a", "rows"], g.loc["a", "fails"]) == (4, 2)
    assert g.loc["a", "fail_rate"] == pytest.approx(0.5)
    assert g.loc["a", "fail_rate_lo"] < 0.5 < g.loc["a", "fail_rate_hi"]
    assert g.loc["a", "share_shortfall"] == pytest.approx(0.5)
    assert g.loc["a", "share_ssi_problem"] == 0.0
    assert np.isnan(g.loc["b", "share_other"])  # no fails: the mix is undefined, not zero


def test_risk_ratio_ci_katz():
    r = proportion_diff_ci(30, 100, 20, 200)
    se = np.sqrt(1 / 30 - 1 / 100 + 1 / 20 - 1 / 200)
    assert r["risk_ratio"] == pytest.approx(3.0)
    assert r["rr_lo"] == pytest.approx(3.0 * np.exp(-1.959964 * se), rel=1e-5)
    assert r["rr_hi"] == pytest.approx(3.0 * np.exp(1.959964 * se), rel=1e-5)
    assert np.isnan(proportion_diff_ci(0, 100, 20, 200)["rr_lo"])


def test_flag_table_matches_two_proportions():
    df = pd.DataFrame(
        {"is_cross_border": [1] * 10 + [0] * 30, "failed": [1] * 4 + [0] * 6 + [1] * 3 + [0] * 27}
    )
    t = flag_table(df, ("is_cross_border",)).iloc[0]
    assert (t["rows_with"], t["rows_without"]) == (10, 30)
    assert t["fail_rate_with"] == pytest.approx(0.4)
    assert t["fail_rate_without"] == pytest.approx(0.1)
    assert t["risk_ratio"] == pytest.approx(4.0)
    assert t["with_lo"] < 0.4 < t["with_hi"]
    one_sided = pd.DataFrame({"is_period_end": [0] * 5, "failed": [0, 1, 0, 0, 0]})
    assert flag_table(one_sided, ("is_period_end",)).empty  # no trades with the flag: skipped


def test_volatility_buckets_use_daily_values_of_train_days():
    days = pd.bdate_range("2024-01-02", periods=10)
    # train: day i has level i (one value per day) but day 9 has 91 trades; validation: day 10
    rows = [
        (d, float(i), "train") for i, d in enumerate(days[:9]) for _ in range(91 if i == 8 else 1)
    ]
    rows += [(days[9], 100.0, "val_cal")] * 5
    df = pd.DataFrame(rows, columns=["trade_date", "market_volatility_level", "split"])
    df["failed"], df["fail_reason"] = 0, None
    vol, edges = volatility_table(df, CLASSES, n=2)
    np.testing.assert_allclose(edges, [4.0])  # median of the 9 daily values, not of the trades
    assert vol["bucket"].tolist() == ["Q1", "Q2"]
    assert vol.set_index("bucket").loc["Q2", "days"] == 6  # days 4-8 of train + the val day


def test_nice_ticks_are_round_inside_and_spaced():
    for lo, hi in ((0.004, 0.15), (0.0, 20000.0), (9.5, 44.0), (0.05, 300.0)):
        t = _nice_ticks(lo, hi)
        assert len(t) >= 2 and all(lo <= v <= hi for v in t)
        assert np.all(np.diff(np.log1p(t)) >= (np.log1p(hi) - np.log1p(lo)) / 6 - 1e-12)


def test_counterparty_concentration_and_cold_start_without_test_labels():
    lab = pd.DataFrame(
        {
            "cpty_id": [1] * 6 + [2] * 2 + [3] * 2 + [4] * 2,
            "failed": [1, 1, 1, 0, 0, 0] + [1, 0] + [0, 0] + [1, 0],
            "split": ["train"] * 10 + ["val_cal"] * 2,
        }
    )
    test = pd.DataFrame({"cpty_id": [1, 5, 5, 6]})
    cp = counterparty_tables(lab, test)
    conc = cp["concentration"]
    # 4 counterparties: the top 10% rounds up to 1, counterparty 1 (3 of the 5 fails)
    assert (conc["counterparties"], conc["top_n"]) == (4, 1)
    assert conc["share_of_fails"] == pytest.approx(3 / 5)
    assert conc["share_of_trades"] == pytest.approx(6 / 12)
    cold = cp["cold_start"].set_index("split")
    assert cold.loc["val_cal", "cold_start_share"] == 1.0  # counterparty 4 is not in train
    assert cold.loc["val_cal", "fail_rate_cold"] == pytest.approx(0.5)
    assert cold.loc["test", "cold_start_share"] == pytest.approx(0.75)
    assert np.isnan(cold.loc["test", "fail_rate_cold"])  # never computed from test labels


def test_realism_template_leaves_public_columns_empty():
    overall = {"fail_rate": 0.03, "lo": 0.029, "hi": 0.031}
    by_asset = pd.DataFrame(
        {"level": ["equity"], "fail_rate": [0.03], "fail_rate_lo": [0.02], "fail_rate_hi": [0.04]}
    )
    flags = pd.DataFrame(
        {
            "feature": ["is_period_end", "is_cross_border"],
            "fail_rate_with": [0.04, 0.05],
            "fail_rate_without": [0.03, 0.02],
            "risk_ratio": [1.3, 2.5],
            "rr_lo": [1.2, 2.4],
            "rr_hi": [1.4, 2.6],
        }
    )
    vol = pd.DataFrame({"bucket": ["Q1", "Q5"], "rows": [1000, 1000], "fails": [20, 40]})
    t = realism_template(overall, by_asset, flags, vol, dict.fromkeys(CLASSES, 0.25))
    assert set(t["area"]) == {
        "Overall",
        "Asset class",
        "Period end",
        "Cross-border",
        "Volatility",
        "Reason mix",
    }
    for col in PUBLIC_COLUMNS:
        assert (t[col] == "").all()


def test_eda_and_report_run_on_synthetic_splits(tmp_path, dev_cfg, make_trades) -> None:
    cfg = Config(dev_cfg.to_dict(), root=tmp_path)
    starts = {
        "train": "2024-01-02",
        "val_tune": "2025-05-01",
        "val_cal": "2025-07-01",
        "test": "2025-09-01",
    }
    offsets = {"train": 0, "val_tune": 16, "val_cal": 18, "test": 20}
    for i, split in enumerate(SPLITS):
        df = make_trades(n=600, seed=i, start=starts[split])
        df["month_idx"] = (df["month_idx"] + offsets[split]).astype(np.int8)
        df.loc[df.index % 3 == 0, "settlement_lag_bd"] = np.int8(2)
        path = split_path(cfg, split)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)

    _, test = load_eda_data(cfg, FeatureSpec.from_config(cfg))
    assert not set(LABEL_COLUMNS) & set(test.columns)  # test is loaded without labels

    summary = run_eda(cfg)
    assert summary["rows"] == {s: 600 for s in SPLITS}
    assert summary["t1_vs_t2"] is not None
    text = build_eda_report(cfg).read_text(encoding="utf-8")
    for n in range(1, 11):
        assert f"\n## {n}. " in text
    for name in (
        "eda_daily_volume_fails",
        "eda_numeric_by_outcome",
        "eda_segments",
        "eda_counterparties",
        "eda_notional_by_asset_class",
    ):
        assert (cfg.figures_dir / f"{name}.png").exists()
