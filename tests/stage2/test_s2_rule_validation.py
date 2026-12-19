"""Phase 2 rule validation on toy data: metrics, Wilson CIs, keep criteria, co-firing, coverage."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.proportion import proportion_confint

from settlefail.stage2 import rule_validation as V
from settlefail.stage2.rules import Clause, Rule

REASONS = ["ssi_problem", "shortfall", "unmatched", "other"]


def _rule(rid: str, cause: str) -> Rule:
    return Rule(rid, "all", (Clause("is_cross_border", "==", 1),), cause=cause)


@pytest.fixture()
def toy():
    """10 trades: 6 fails. Rule A (ssi) fires on trades 0-4, rule B (shortfall) on 4-6."""
    failed = [1, 1, 1, 0, 1, 1, 1, 0, 0, 0]
    reason = ["ssi_problem", "ssi_problem", "shortfall", None, "ssi_problem",
              "shortfall", "other", None, None, None]  # fmt: skip
    labels = pd.DataFrame({"failed": failed, "fail_reason": reason})
    fires = pd.DataFrame(
        {
            "A": [1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
            "B": [0, 0, 0, 0, 1, 1, 1, 0, 0, 0],
        }
    ).astype(bool)
    return fires, labels, [_rule("A", "ssi_problem"), _rule("B", "shortfall")]


def test_wilson_matches_statsmodels_and_nan_for_empty():
    lo, hi = V.wilson([3, 0], [10, 0])
    elo, ehi = proportion_confint(3, 10, alpha=0.05, method="wilson")
    assert lo[0] == pytest.approx(elo) and hi[0] == pytest.approx(ehi)
    assert np.isnan(lo[1]) and np.isnan(hi[1])


def test_rule_metrics_on_toy(toy):
    fires, labels, rules = toy
    t = V.rule_metrics(fires, labels, rules, REASONS, B=50, seed=0).set_index("id")
    a = t.loc["A"]
    assert a["trades_fired"] == 5 and a["fails_fired"] == 4
    assert a["fail_rate_fired"] == pytest.approx(4 / 5)
    assert a["fail_rate_not_fired"] == pytest.approx(2 / 5)
    assert a["fail_rate_lift"] == pytest.approx(2.0)
    assert a["cause_hits"] == 3 and a["precision"] == pytest.approx(3 / 4)
    lo, _ = proportion_confint(3, 4, alpha=0.05, method="wilson")
    assert a["precision_lo"] == pytest.approx(lo)
    assert a["base_share"] == pytest.approx(3 / 6)  # 3 ssi fails of 6
    assert a["lift_lower"] == pytest.approx(lo / 0.5)
    assert a["coverage"] == pytest.approx(3 / 3)
    b = t.loc["B"]
    assert b["fails_fired"] == 3 and b["cause_hits"] == 1
    assert b["coverage"] == pytest.approx(1 / 2)
    assert 0 <= a["cramers_v"] <= 1 and a["cramers_v_lo"] <= a["cramers_v"] + 1e-12
    assert (t["p_holm"] >= t["p"] - 1e-12).all()


def test_rule_that_never_fires_has_no_test(toy):
    fires, labels, rules = toy
    fires = fires.assign(C=False)
    t = V.rule_metrics(fires, labels, [*rules, _rule("C", "other")], REASONS, B=20)
    c = t.set_index("id").loc["C"]
    assert c["trades_fired"] == 0 and np.isnan(c["precision"]) and np.isnan(c["p"])
    assert t.set_index("id").loc[["A", "B"], "p_holm"].notna().all()


def test_keep_criteria_all_must_hold():
    t = pd.DataFrame(
        {
            "fails_fired": [300, 299, 500, 500, 500],
            "precision_lo": [0.50, 0.9, 0.49, 0.6, np.nan],
            "lift_lower": [1.5, 3.0, 2.0, 1.49, np.nan],
        }
    )
    keep = {"min_fired_fails": 300, "min_precision_lower": 0.5, "min_lift_lower": 1.5}
    out = V.apply_keep(t, keep)
    assert out["kept"].tolist() == [True, False, False, False, False]
    assert out["crit_fired_fails"].tolist() == [True, False, True, True, True]


def test_cofire_matrix(toy):
    fires, _, _ = toy
    m = V.cofire_matrix(fires)
    assert m.loc["A", "A"] == 1 and m.loc["A", "B"] == pytest.approx(1 / 5)
    assert m.loc["B", "A"] == pytest.approx(1 / 3)
    empty = V.cofire_matrix(fires.assign(C=False))
    assert np.isnan(empty.loc["C", "A"])


def test_coverage_table_and_unexplained_share(toy):
    fires, labels, rules = toy
    kept = [rules[0]]  # only A
    cov = V.coverage_table(fires, labels, kept, REASONS).set_index("cause")
    assert cov.loc["ssi_problem", "coverage"] == pytest.approx(1.0)
    assert cov.loc["shortfall", "kept_rules"] == "none"
    assert cov.loc["shortfall", "coverage"] == 0
    # fails where A does not fire: trades 5 and 6 -> 2 of 6
    assert cov.loc["all fails: no kept rule fires", "coverage"] == pytest.approx(2 / 6)


def test_rule_dict_round_trip():
    from settlefail.config import load_config
    from settlefail.stage2.rules import parse_rule, rule_to_dict

    cfg = load_config("configs/dev.yaml")
    r = Rule("X", "any", (Clause("market_volatility_level", ">", 19.5), Clause("is_cross_border", "==", 1)),
             cause="other", rationale="toy")  # fmt: skip
    back = parse_rule(rule_to_dict(r), cfg)
    assert back == r
