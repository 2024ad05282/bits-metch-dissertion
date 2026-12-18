"""Stage 2 Phase 1: the cost calculator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from settlefail.stage2 import cost
from settlefail.stage2.config import ACTING, load_stage2_config

REASONS = ("ssi_problem", "shortfall", "unmatched", "other")


@pytest.fixture(scope="module")
def params():
    return cost.CostParams.from_config(load_stage2_config("configs/dev.yaml"))


def worked_example_params() -> cost.CostParams:
    """The design discussion's example, set explicitly (not the config defaults)."""
    eff = np.zeros((4, 4))
    eff[0, 0] = 0.8  # E[fix_ssi, ssi_problem]
    return cost.CostParams(
        reasons=REASONS,
        actions=ACTING,
        rate_bp={"equity": 1.0},
        days_late=np.array([2.0, 1.0, 1.0, 1.0]),  # D_ssi_problem = 2
        fixed_cost=0.0,
        eff=eff,
        cost_eur=np.array([20.0, 50.0, 10.0, 50.0]),
        cost_bp=np.zeros(4),
        hours=np.array([0.25, 0.5, 0.25, 0.5]),
    )


def test_worked_example():
    p = worked_example_params()
    res = cost.compute([5_000_000.0], ["equity"], [0.30], [[0.70, 0.05, 0.10, 0.15]], p)
    i = ACTING.index("fix_ssi")
    assert res.loss[0, 0] == pytest.approx(1000.0)  # 5M x 1 bp x 2 days
    assert res.epa[0, i] == pytest.approx(168.0)
    assert res.nb[0, i] == pytest.approx(148.0)
    assert res.v[0, i] == pytest.approx(592.0)


def test_bp_units(params):
    # 1 bp of EUR 1M is EUR 100 per day; a 0.2 bp notional cost on EUR 1M is EUR 20
    p = params.with_(days_late=np.ones(4), fixed_cost=0.0)
    loss = cost.losses([1_000_000.0], ["equity"], p)
    assert loss[0] == pytest.approx([100.0] * 4)
    k = cost.action_costs([1_000_000.0], params)
    i = ACTING.index("arrange_borrow")
    assert params.cost_bp[i] == pytest.approx(0.2)
    assert k[0, i] == pytest.approx(params.cost_eur[i] + 20.0)
    gov = cost.losses([1_000_000.0], ["government_bond"], p)
    assert gov[0, 0] == pytest.approx(10.0)  # 0.1 bp


def test_fixed_cost_enters_every_loss(params):
    p = params.with_(fixed_cost=100.0)
    a = cost.losses([1e6], ["equity"], params)
    b = cost.losses([1e6], ["equity"], p)
    assert b - a == pytest.approx(np.full((1, 4), 100.0))


@pytest.mark.parametrize(
    "notional, asset, pf, q",
    [
        ([np.nan], ["equity"], [0.1], [[0.25] * 4]),
        ([1e6], ["equity"], [np.nan], [[0.25] * 4]),
        ([1e6], ["equity"], [0.1], [[0.25, 0.25, np.nan, 0.25]]),
        ([1e6], ["crypto"], [0.1], [[0.25] * 4]),
        ([1e6], [None], [0.1], [[0.25] * 4]),
    ],
)
def test_missing_inputs_raise(params, notional, asset, pf, q):
    with pytest.raises(ValueError):
        cost.compute(notional, asset, pf, q, params)


def test_vectorised_equals_scalar(params):
    rng = np.random.default_rng(7)
    n = 300
    notional = rng.lognormal(14, 2, n)
    assets = rng.choice(list(params.rate_bp), n)
    pf = rng.uniform(0, 1, n)
    q = rng.dirichlet(np.ones(4), n)
    for p in (params, params.with_(fixed_cost=250.0), params.with_(unit_money=True)):
        res = cost.compute(notional, assets, pf, q, p)
        for i in range(0, n, 17):
            ref = cost.scalar_cost(notional[i], assets[i], pf[i], q[i], p)
            assert res.ep[i] == pytest.approx(ref["ep"], rel=1e-12, abs=1e-9)
            for j, a in enumerate(ACTING):
                for key, arr in (("epa", res.epa), ("k", res.k), ("nb", res.nb), ("v", res.v)):
                    assert arr[i, j] == pytest.approx(ref[a][key], rel=1e-12, abs=1e-9)


def test_unit_money_ignores_notional(params):
    p = params.with_(unit_money=True)
    res = cost.compute([1e3, 1e9], ["equity", "repo"], [0.2, 0.2], [[0.25] * 4] * 2, p)
    assert np.allclose(res.nb[0], res.nb[1]) and np.allclose(res.k, 0.0)
    i = ACTING.index("escalate")
    assert res.nb[0, i] == pytest.approx(0.2 * 0.5)  # P x sum q E, loss 1, cost 0


def test_escalation_can_win_when_the_cause_is_uncertain(params):
    """The expectation runs over every reason: a flat reason mix favours escalation."""
    q_flat = [[0.26, 0.25, 0.24, 0.25]]
    res = cost.compute([2e7], ["equity"], [0.5], q_flat, params)
    best = ACTING[int(np.argmax(res.nb[0]))]
    assert best == "escalate"
    q_sure = [[0.97, 0.01, 0.01, 0.01]]
    res = cost.compute([2e7], ["equity"], [0.5], q_sure, params)
    assert ACTING[int(np.argmax(res.nb[0]))] == "fix_ssi"


def test_compute_frame_refuses_labels(params):
    df = pd.DataFrame(
        {
            "notional": [1e6],
            "asset_class": ["equity"],
            "p_fail_final": [0.1],
            **{f"p_reason_{r}": [0.25] for r in REASONS},
        }
    )
    res = cost.compute_frame(df, params)
    assert res.frame().shape[0] == 1
    from settlefail.stage2.io import LabelFirewallError

    with pytest.raises(LabelFirewallError):
        cost.compute_frame(df.assign(failed=[1]), params)
