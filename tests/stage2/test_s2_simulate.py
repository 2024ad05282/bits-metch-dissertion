"""Stage 2 Phase 4: the day simulator, the oracle, the baselines and the metrics on toy data,
checked against hand-computed outcomes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from settlefail.stage2 import baselines, metrics, simulate
from settlefail.stage2.config import ACTING, load_stage2_config
from settlefail.stage2.oracle import oracle_queue

REASONS = ("ssi_problem", "shortfall", "unmatched", "other")


@pytest.fixture(scope="module")
def cfg():
    return load_stage2_config("configs/dev.yaml")


def _toy():
    """Two days. Day 0: trades 1-3; day 1: trade 4. Equity notionals (1 bp/day)."""
    df = pd.DataFrame(
        {
            "trade_id": [1, 2, 3, 4],
            "settle_date": pd.to_datetime(["2025-07-01"] * 3 + ["2025-07-02"]),
            "notional": [10e6, 20e6, 5e6, 8e6],
            "asset_class": ["equity"] * 4,
        }
    )
    labels = pd.DataFrame(
        {
            "trade_id": [1, 2, 3, 4],
            "failed": [1, 1, 0, 1],
            "fail_reason": ["ssi_problem", "shortfall", None, "other"],
        }
    )
    return df, labels


def test_simulator_against_hand_computed_outcomes(cfg):
    df, labels = _toy()
    truth = simulate.build_truth(df, labels, cfg)
    # true losses (config: D = 1 for ssi_problem, 3 for shortfall and other; 1 bp per day)
    assert truth.loss_true.tolist() == pytest.approx([1000.0, 6000.0, 0.0, 2400.0])
    action = np.array(["fix_ssi", "chase_confirmation", "escalate", "escalate"], dtype=object)
    selected = np.array([True, True, True, True])
    daily = simulate.simulate(truth, action, selected)
    d0, d1 = daily.iloc[0], daily.iloc[1]
    # day 0: fix_ssi on an ssi fail prevents 0.85 x 1000; chase on a shortfall prevents nothing;
    # escalate on a settling trade is a wasted review
    assert d0["penalty_avoided"] == pytest.approx(850.0)
    assert d0["fails_prevented"] == pytest.approx(0.85)
    assert d0["reviews"] == 3 and d0["wasted_reviews"] == 1 and d0["escalations"] == 1
    assert d0["hours_used"] == pytest.approx(0.25 + 0.25 + 0.5)
    assert d0["action_cost"] == pytest.approx(20 + 10 + 50)
    assert d0["net_saving"] == pytest.approx(850 - 80)
    assert d0["no_review_penalty"] == pytest.approx(7000.0) and d0["fails"] == 2
    assert d0["penalty_avoided_fix_ssi"] == pytest.approx(850.0)
    # day 1: escalate on an 'other' fail prevents 0.5 x 2400
    assert d1["penalty_avoided"] == pytest.approx(1200.0)
    assert d1["net_saving"] == pytest.approx(1150.0)
    assert d1["reviews_escalate"] == 1


def test_unselected_and_no_action_trades_count_nothing(cfg):
    df, labels = _toy()
    truth = simulate.build_truth(df, labels, cfg)
    action = np.array(["fix_ssi", "no_action", "escalate", "escalate"], dtype=object)
    daily = simulate.simulate(truth, action, np.array([False, True, False, False]))
    assert daily[["reviews", "penalty_avoided", "hours_used"]].to_numpy().sum() == 0


def test_oracle_reviews_failing_trades_with_the_correct_action(cfg):
    df, labels = _toy()
    truth = simulate.build_truth(df, labels, cfg)
    q = oracle_queue(truth, cfg)
    assert q["action"].tolist() == ["fix_ssi", "arrange_borrow", "no_action", "escalate"]
    assert q["tier"].tolist() == [2, 2, 0, 2]
    # value = (E x L - K) / hours: (0.85 x 1000 - 20) / 0.25
    assert q["rank_value"].iloc[0] == pytest.approx(3320.0)
    # arrange_borrow: (0.75 x 6000 - 50 - 20e6 x 0.2 bp) / 0.5 = (4500 - 50 - 400) / 0.5
    assert q["rank_value"].iloc[1] == pytest.approx(8100.0)


def test_baseline_queues(cfg):
    df = pd.DataFrame(
        {
            "trade_id": [1, 2, 3],
            "settle_date": pd.to_datetime(["2025-07-01"] * 3),
            "p_fail_final": [0.1, 0.5, 0.3],
            "p_reason_ssi_problem": [0.7, 0.1, 0.2],
            "p_reason_shortfall": [0.1, 0.6, 0.2],
            "p_reason_unmatched": [0.1, 0.2, 0.5],
            "p_reason_other": [0.1, 0.1, 0.1],
            "ssi_match_status": ["match", "mismatch", "match"],
            "obligation_coverage_ratio": [0.5, 1.2, 1.1],
            "hours_to_confirmation": [2.0, 1.0, np.nan],
            "amendment_count": [0, 0, 0],
            "holiday_in_settlement_window": [0, 0, 0],
            "is_cross_border": [0, 0, 0],
        }
    )
    r = baselines.queue("risk_only", df, cfg, np.zeros(3), None)
    assert r["action"].tolist() == ["fix_ssi", "arrange_borrow", "chase_confirmation"]
    assert r["rank_value"].tolist() == [0.1, 0.5, 0.3]
    s = baselines.queue("static", df, cfg, np.zeros(3), None, seed=0)
    # trade 1: coverage < 1 (priority 2); trade 2: SSI mismatch (priority 1);
    # trade 3: confirmation time missing (priority 3)
    assert s["action"].tolist() == ["arrange_borrow", "fix_ssi", "chase_confirmation"]
    order = np.argsort(-s["rank_value"].to_numpy())
    assert order.tolist() == [1, 0, 2]  # priority first
    mc = pd.DataFrame(
        {"trade_id": [1, 2, 3], "p_mc_no_action": [0.9, 0.2, 0.5], "p_mc_fix_ssi": [0.02, 0.1, 0.1],
         "p_mc_arrange_borrow": [0.03, 0.5, 0.1], "p_mc_chase_confirmation": [0.04, 0.1, 0.2],
         "p_mc_escalate": [0.01, 0.1, 0.1]}
    )  # fmt: skip
    m = baselines.queue("multiclass_xgb", df, cfg, np.zeros(3), mc)
    assert m["action"].tolist() == ["chase_confirmation", "arrange_borrow", "chase_confirmation"]
    assert m["rank_value"].to_numpy() == pytest.approx([0.1, 0.8, 0.5])
    cls = baselines.classification_actions("multiclass_xgb", df, cfg, mc)
    assert cls.tolist() == ["no_action", "arrange_borrow", "no_action"]


def test_classification_view(cfg):
    labels = pd.DataFrame(
        {
            "failed": [1, 1, 0, 0, 1],
            "fail_reason": ["ssi_problem", "other", None, None, "shortfall"],
        }
    )
    truth = metrics.true_classes(labels, cfg)
    assert truth.tolist() == ["fix_ssi", "escalate", "no_action", "no_action", "arrange_borrow"]
    pred = {
        "m": np.array(["fix_ssi", "fix_ssi", "no_action", "escalate", "escalate"], dtype=object)
    }
    in_f = np.array([True, True, True, True, True])
    summ, per, conf = metrics.classification_view(pred, truth, in_f)
    r = summ.iloc[0]
    assert r["acted_fails"] == 3
    assert r["cause_action_accuracy"] == pytest.approx(1 / 3)
    assert r["escalation_tolerant_accuracy"] == pytest.approx(2 / 3)
    assert r["no_action_share"] == pytest.approx(1 / 5)
    assert r["no_action_settled_share"] == pytest.approx(1.0)
    assert conf["m"].loc["fix_ssi", "fix_ssi"] == 1 and conf["m"].loc["escalate", "fix_ssi"] == 1


def test_seed_mean_and_summary():
    rows = []
    for m, seed, vals in (("random", 0, [1.0, 3.0]), ("random", 1, [3.0, 5.0]),
                          ("oracle", -1, [10.0, 10.0])):  # fmt: skip
        for d, v in enumerate(vals):
            rows.append(
                {"method": m, "seed": seed, "budget": 0.02, "mode": "hours", "day": d,
                 "date": pd.Timestamp("2025-07-01") + pd.Timedelta(days=d),
                 "penalty_avoided": v, "net_saving": v - 1, "fails_prevented": v / 10,
                 "hours_used": 1.0, "reviews": 4.0, "wasted_reviews": 1.0, "escalations": 2.0,
                 "action_cost": 1.0, "no_review_penalty": 20.0}
            )  # fmt: skip
    daily = pd.DataFrame(rows)
    dm = metrics.seed_mean(daily)
    assert dm.loc[dm["method"] == "random", "penalty_avoided"].tolist() == [2.0, 4.0]
    s = metrics.summary(daily, B=50, seed=0).set_index("method")
    assert s.loc["random", "total_penalty_avoided"] == 6.0
    assert s.loc["random", "share_of_oracle"] == pytest.approx(6 / 20)
    assert s.loc["random", "wasted_share"] == pytest.approx(0.25)
    assert s.loc["random", "escalation_rate"] == pytest.approx(0.5)
    assert s.loc["random", "hours_per_prevented_fail"] == pytest.approx(2 / 0.6)


def test_every_acting_action_is_known():
    assert set(baselines.MC_CLASSES) == {"no_action", *ACTING}
