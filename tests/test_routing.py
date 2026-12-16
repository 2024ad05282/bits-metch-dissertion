"""Phase 8: segment routing on val_cal (no API, synthetic scores)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from conftest import synthetic_trades  # tests/ is on sys.path (pytest prepend mode)
from settlefail.config import Config
from settlefail.data.load import split_path
from settlefail.evaluation.report import _routing_section
from settlefail.models import phase6, phase7
from settlefail.models.routing import COLD, run_routing, score_path, segment_labels

BIG = ("equity", "hedge_fund")  # TabPFN is perfect here and the segment is large: rule (b)
COLD_CPTY = 99  # never in train (train counterparties are 0-19)


def test_segment_labels_flag_unseen_counterparties_as_cold_start() -> None:
    df = pd.DataFrame(
        {
            "asset_class": ["equity", "repo", "etf"],
            "cpty_type": ["custodian"] * 3,
            "cpty_id": [1, 2, 7],
        }
    )
    seg = segment_labels(df, ["asset_class", "cpty_type"], seen=np.array([1, 2]))
    assert seg.tolist() == ["equity x custodian", "repo x custodian", COLD]


def _scores(y: np.ndarray, good: np.ndarray, rng) -> np.ndarray:
    """Perfect ranking where ``good`` (fails above 0.5, non-fails below), noise elsewhere."""
    u = rng.uniform(0, 0.5, len(y))
    return np.where(good, np.where(y == 1, 0.5 + u, u), rng.uniform(0, 1, len(y)))


@pytest.fixture
def routed_cfg(tmp_path, dev_cfg) -> Config:
    data = dev_cfg.to_dict()
    data["evaluation"]["bootstrap_B"] = 50
    cfg = Config(data, root=tmp_path)
    train = synthetic_trades(dev_cfg, n=3000, seed=0)
    vc = synthetic_trades(dev_cfg, n=3000, seed=1, start="2025-07-01")
    vc.loc[:999, "asset_class"], vc.loc[:999, "cpty_type"] = BIG
    vc.loc[2900:, "cpty_id"] = COLD_CPTY  # 100 cold-start trades: too few fails for rule (b)
    for split, df in (("train", train), ("val_tune", vc), ("val_cal", vc)):
        path = split_path(cfg, split)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)

    y = vc["failed"].to_numpy()
    big = ((vc["asset_class"] == BIG[0]) & (vc["cpty_type"] == BIG[1])).to_numpy()
    cold = (vc["cpty_id"] == COLD_CPTY).to_numpy()
    rng = np.random.default_rng(0)
    cfg.scores_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "trade_id": vc["trade_id"],
            "p_fail_lr": rng.uniform(0, 1, len(y)),
            "p_fail_xgb": _scores(y, ~(big | cold), rng),
        }
    ).to_parquet(phase6.calibrated_path(cfg), index=False)
    pd.DataFrame(
        {"trade_id": vc["trade_id"], "p_fail_tabpfn": _scores(y, big | cold, rng)}
    ).to_parquet(phase7.score_path(cfg, "val_cal"), index=False)
    return cfg


def test_routing_applies_both_rules_and_never_loses_to_a_single_model(routed_cfg) -> None:
    cfg = routed_cfg
    summary = run_routing(cfg)
    table = pd.read_csv(cfg.tables_dir / "routing_table.csv").set_index("segment")
    big = " x ".join(BIG)

    # rule (b): TabPFN better with the 90% CI above zero and >= 30 val_cal fails
    assert table.loc[big, "rule_b_tabpfn_better"] and table.loc[big, "val_fails"] >= 30
    assert summary["rule_b_segments"] == [big]
    # rule (a): cold start has 0 train fails; N = 1 sends it (and only it) to TabPFN by size
    assert summary["N"] == 1
    assert table.loc[COLD, "train_fails"] == 0 and table.loc[COLD, "rule_a_few_train_fails"]
    assert summary["cold_start"]["val_rows"] == 100 and summary["cold_start"]["counterparties"] == 1
    assert set(table.index[table["route"] == "tabpfn"]) == {big, COLD}

    routed = pd.read_parquet(score_path(cfg))
    vc = pd.read_parquet(split_path(cfg, "val_cal"))
    assert np.array_equal(routed["trade_id"], vc["trade_id"]) and len(routed) == 3000
    cal = pd.read_parquet(phase6.calibrated_path(cfg))
    tab = pd.read_parquet(phase7.score_path(cfg, "val_cal"))
    to_tab = routed["model_used"].eq("tabpfn").to_numpy()
    cold = (vc["cpty_id"] == COLD_CPTY).to_numpy()
    in_big = ((vc["asset_class"] == BIG[0]) & (vc["cpty_type"] == BIG[1])).to_numpy() & ~cold
    assert np.array_equal(to_tab, in_big | cold) and to_tab.sum() == summary["trades_to_tabpfn"]
    assert np.array_equal(routed["cold_start"], cold)
    expected = np.where(to_tab, tab["p_fail_tabpfn"], cal["p_fail_xgb"])
    assert np.allclose(routed["p_fail_final"], expected)

    pr = summary["pr_auc"]
    assert pr["routed"] == pytest.approx(1.0) and pr["routed"] > max(pr["xgb"], pr["tabpfn"])
    rules = json.loads((cfg.models_dir / "routing.json").read_text(encoding="utf-8"))
    assert rules["N"] == 1 and rules["routes"][big] == "tabpfn" and rules["default"] == "xgb"
    assert COLD_CPTY not in rules["train_counterparties"]
    for name in ("routing_n_curve", "routing_segments"):
        assert (cfg.figures_dir / f"{name}.png").exists()

    text = "\n".join(_routing_section(cfg))
    for heading in ("## 6. Segment routing", "### 6.2", "### 6.3", "### 6.4"):
        assert heading in text


def test_routing_needs_the_calibrated_scores_first(routed_cfg) -> None:
    phase7.score_path(routed_cfg, "val_cal").unlink()
    with pytest.raises(FileNotFoundError, match="tabpfn-score"):
        run_routing(routed_cfg)
