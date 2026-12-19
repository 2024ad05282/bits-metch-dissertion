"""Stage 2 Phase M5: the statistics and helpers of the preliminary analyses."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.contingency_tables import Table

from settlefail.stage2 import experiments as X


def test_cochran_armitage_textbook_example():
    # Agresti, Categorical Data Analysis: alcohol consumption and malformation, scores
    # (0, 0.5, 1.5, 4, 7); the trend statistic is about 6.57 (p about 0.010)
    x = [48, 38, 5, 1, 1]
    n = [17114, 14502, 793, 127, 38]
    r = X.cochran_armitage(x, n, [0, 0.5, 1.5, 4.0, 7.0])
    assert r["z"] ** 2 == pytest.approx(6.57, abs=0.01)
    assert r["p"] == pytest.approx(0.0104, abs=0.0002)
    t = Table(np.array([x, [a - b for a, b in zip(n, x, strict=True)]]).T)
    ref = t.test_ordinal_association(row_scores=np.array([0, 0.5, 1.5, 4, 7]),
                                     col_scores=np.array([1, 0]))  # fmt: skip
    assert r["z"] == pytest.approx(ref.zscore, rel=1e-3)


def test_cochran_armitage_direction_and_degenerate_cases():
    up = X.cochran_armitage([10, 20, 30], [50, 50, 50])
    down = X.cochran_armitage([30, 20, 10], [50, 50, 50])
    assert up["z"] > 0 > down["z"] and up["p"] == pytest.approx(down["p"])
    assert np.isnan(X.cochran_armitage([0, 0, 0], [5, 5, 5])["z"])  # no variation
    assert X.cochran_armitage([1, 2, 3], [0, 4, 5])["groups"] == 2  # empty group dropped


def test_two_by_two_uses_fisher_for_small_counts():
    small = X.two_by_two(2, 4, 9, 10)
    assert small["test"] == "Fisher exact"
    big = X.two_by_two(300, 1000, 400, 1000)
    assert big["test"] == "chi-square" and big["p"] < 1e-5
    assert X.two_by_two(1, 0, 3, 5)["test"] == "n/a"


def test_pick_worked_trades_is_deterministic_and_reports_missing_actions():
    dec = pd.DataFrame(
        {
            "trade_id": [5, 3, 9, 1, 2],
            "action": ["fix_ssi", "fix_ssi", "fix_ssi", "no_action", "escalate"],
            "nb_chosen": [10.0, 20.0, 30.0, 0.0, 7.0],
            "nb_fix_ssi": [10, 20, 30, -5, 1],
            "nb_arrange_borrow": [0, 0, 0, -9, 0],
            "nb_chase_confirmation": [0, 0, 0, -2, 0],
            "nb_escalate": [0, 0, 0, -3, 7],
        }
    )
    w = X.pick_worked_trades(dec).set_index("action")
    assert w.loc["fix_ssi", "trade_id"] == 3  # median 20
    assert w.loc["no_action", "median_nb"] == -2
    assert pd.isna(w.loc["arrange_borrow", "trade_id"])  # the action never occurs


def test_accuracy_rows_wilson():
    g = pd.Series(["low", "low", "high", "high", "high"])
    hit = np.array([True, False, True, True, False])
    t = X.accuracy_rows(g, hit, ("low", "medium", "high")).set_index("group")
    assert t.loc["low", "accuracy"] == 0.5 and t.loc["high", "accuracy"] == pytest.approx(2 / 3)
    assert t.loc["medium", "failed_trades"] == 0 and np.isnan(t.loc["medium", "lo"])
