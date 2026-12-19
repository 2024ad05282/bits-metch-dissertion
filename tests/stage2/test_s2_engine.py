"""Stage 2 Phase 3: confidence scorer, decision table, capacity, break-even values, the engine."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from settlefail.stage2 import capacity, confidence, cost, decision, engine, explain
from settlefail.stage2.config import ACTING, load_stage2_config
from settlefail.stage2.rules import Clause, Rule

REASONS = ("ssi_problem", "shortfall", "unmatched", "other")
ESC = ACTING.index("escalate")


@pytest.fixture(scope="module")
def cfg():
    return load_stage2_config("configs/dev.yaml")


@pytest.fixture(scope="module")
def conf_params(cfg):
    return confidence.ConfidenceParams.from_config(cfg)


def dec_params(**kw) -> decision.DecisionParams:
    base = {
        "actions": ACTING,
        "reason_action": np.array([0, 1, 2, 3]),
        "hv_limit": 50e6,
        "high_value_min_p_fail": 0.05,
        "unexplained_min_p_fail": 0.25,
        "cold_start_enabled": True,
        "hours": np.array([0.25, 0.5, 0.25, 0.5]),
    }
    base.update(kw)
    return decision.DecisionParams(**base)


# --------------------------------------------------------------------------------------
# confidence
# --------------------------------------------------------------------------------------
def test_confidence_points(conf_params):
    q = np.array(
        [
            [0.80, 0.10, 0.05, 0.05],  # margin 0.70 -> +1
            [0.40, 0.30, 0.20, 0.10],  # margin 0.10 -> -1
            [0.50, 0.25, 0.15, 0.10],  # margin 0.25 -> 0
            [0.30, 0.60, 0.05, 0.05],  # r1 = shortfall, margin 0.30 -> 0
        ]
    )
    rule = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [1, 1, 0, 0]], dtype=bool
    )  # agree, conflict, none, agree
    shap = np.array(
        [[1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0], [0, 0, 0, 1]], dtype=bool
    )  # agree, conflict, none, conflict
    out = confidence.score_confidence(q, rule, shap, conf_params)
    assert out["r1"].tolist() == ["ssi_problem", "ssi_problem", "ssi_problem", "shortfall"]
    assert out["rule_support"].tolist() == ["agree", "conflict", "none", "agree"]
    assert out["shap_support"].tolist() == ["agree", "conflict", "none", "conflict"]
    assert out["conf_score"].tolist() == [4, -4, 0, 1]  # 2+1+1, -2-1-1, 0, 2-1+0
    assert out["confidence"].tolist() == ["high", "low", "low", "medium"]


def test_confidence_ablations(conf_params):
    q = np.array([[0.8, 0.1, 0.05, 0.05]])
    rule = np.array([[0, 1, 0, 0]], dtype=bool)
    shap = np.zeros((1, 4), dtype=bool)
    a1 = confidence.score_confidence(q, rule, shap, conf_params, use_rules=False)
    assert a1["rule_support"].iloc[0] == "none" and a1["conf_score"].iloc[0] == 1
    a2 = confidence.score_confidence(q, rule, shap, conf_params, use_scorer=False)
    assert a2["confidence"].iloc[0] == "medium" and a2["rule_support"].iloc[0] == "conflict"


def test_shap_flags_use_positive_contributions_and_the_map(conf_params):
    df = pd.DataFrame(
        {
            "shap_top1_feature": ["ssi_match_status", "cpty_fail_rate_30d"],
            "shap_top1_contrib": [0.5, 0.9],
            "shap_top2_feature": ["chain_depth", "ssi_age_days"],
            "shap_top2_contrib": [-0.2, -0.1],
            "shap_top3_feature": ["is_period_end", "notional_vs_cpty_median"],
            "shap_top3_contrib": [0.1, 0.3],
        }
    )
    f = confidence.shap_flags(df, conf_params)
    assert f[0].tolist() == [True, False, False, True]  # chain_depth is negative: ignored
    assert f[1].tolist() == [False, False, False, False]  # general-risk features only


def test_ties_go_to_the_first_reason():
    r1, margin = confidence.top_two(np.array([[0.4, 0.4, 0.1, 0.1]]))
    assert r1[0] == 0 and margin[0] == 0


# --------------------------------------------------------------------------------------
# decision table
# --------------------------------------------------------------------------------------
def _decide(nb, notional=1e6, p=0.1, cold=False, any_rule=True, conf="medium", r1=0, **kw):
    nb = np.atleast_2d(np.asarray(nb, dtype=float))
    n = len(nb)
    full = lambda v: np.full(n, v)  # noqa: E731
    return decision.decide(
        full(notional).astype(float),
        full(p).astype(float),
        full(cold).astype(bool),
        full(any_rule).astype(bool),
        full(conf).astype(object),
        full(r1).astype(int),
        nb,
        np.full(n, 100.0),
        kw.pop("params", dec_params()),
        kw.pop("variant", decision.VARIANTS["full"]),
    ).iloc[0]


def test_rule1_high_value_wins_over_everything():
    r = _decide([-5, -5, -5, -5], notional=60e6, p=0.06, conf="low", cold=True)
    assert r["reason_code"] == "ESC_HIGH_VALUE" and r["action"] == "escalate" and r["tier"] == 1
    assert r["rank_value"] == 100.0  # tier 1 is ranked by EP


def test_rule1_needs_both_conditions():
    assert _decide([-5] * 4, notional=60e6, p=0.04)["reason_code"] == "NA_NOT_WORTH"
    assert _decide([-5] * 4, notional=40e6, p=0.9)["reason_code"] == "NA_NOT_WORTH"


def test_rule2_no_action_before_escalation_rules():
    r = _decide([0, -1, -2, -3], conf="low", p=0.9, any_rule=False, cold=True)
    assert r["reason_code"] == "NA_NOT_WORTH" and r["action"] == "no_action" and r["tier"] == 0
    assert r["hours"] == 0 and r["nb_chosen"] == 0


def test_rule3_low_confidence():
    r = _decide([10, 0, 0, 5], conf="low", p=0.9, any_rule=False, cold=True)
    assert r["reason_code"] == "ESC_LOW_CONFIDENCE" and r["action"] == "escalate"
    assert r["nb_chosen"] == 5 and r["v_chosen"] == 10 and r["tier"] == 2


def test_rule4_unexplained_risk():
    r = _decide([10, 0, 0, 5], p=0.3, any_rule=False, cold=True)
    assert r["reason_code"] == "ESC_UNEXPLAINED_RISK"
    assert _decide([10, 0, 0, 5], p=0.3, any_rule=True)["reason_code"] == "ACT_BEST_VALUE"
    assert _decide([10, 0, 0, 5], p=0.2, any_rule=False)["reason_code"] == "ACT_BEST_VALUE"


def test_rule5_cold_start():
    assert _decide([10, 0, 0, 5], cold=True)["reason_code"] == "ESC_COLD_START"
    off = dec_params(cold_start_enabled=False)
    assert _decide([10, 0, 0, 5], cold=True, params=off)["reason_code"] == "ACT_BEST_VALUE"


def test_escalation_rules_need_positive_nb_escalate():
    r = _decide([10, 0, 0, -1], conf="low", p=0.9, any_rule=False, cold=True)
    assert r["reason_code"] == "ACT_BEST_VALUE" and r["action"] == "fix_ssi"
    assert bool(r["needs_review"])  # low confidence that fell through to rule 6


def test_rule6_best_value_and_ties():
    r = _decide([1, 7, 3, 2])
    assert r["reason_code"] == "ACT_BEST_VALUE" and r["action"] == "arrange_borrow"
    assert r["v_chosen"] == pytest.approx(14) and not r["needs_review"]
    assert _decide([4, 4, 1, 1])["action"] == "fix_ssi"  # tie: first action
    assert _decide([1, 1, 1, 9])["action"] == "escalate"  # rule 6 may escalate by value


def test_variant_a4_uses_the_most_likely_reasons_action():
    a4 = decision.VARIANTS["A4"]
    r = _decide([1, 7, 3, 2], r1=0, variant=a4)
    assert r["action"] == "fix_ssi" and r["nb_chosen"] == 1
    assert _decide([-1, 7, 3, 2], r1=0, variant=a4)["reason_code"] == "NA_NOT_WORTH"
    assert _decide([1, 7, 3, 2], r1=3, variant=a4)["action"] == "escalate"


def test_variant_a6_and_a1_and_a5():
    a6 = decision.VARIANTS["A6"]
    r = _decide([10, 0, 0, 5], notional=60e6, p=0.9, conf="low", any_rule=False, variant=a6)
    assert r["reason_code"] == "ACT_BEST_VALUE" and r["action"] == "fix_ssi"
    a1 = decision.VARIANTS["A1"]
    assert _decide([10, 0, 0, 5], p=0.3, any_rule=False, variant=a1)["reason_code"] == (
        "ACT_BEST_VALUE"
    )
    a5 = decision.VARIANTS["A5"]
    assert _decide([1, 7, 3, 2], variant=a5)["rank_value"] == 7


# --------------------------------------------------------------------------------------
# Proposition 2: the naive rule is a special case of the expected-value rule
# --------------------------------------------------------------------------------------
def _prop2_params(eff_escalate: float) -> cost.CostParams:
    eff = np.zeros((4, 4))
    eff[0, 0] = eff[1, 1] = eff[2, 2] = 0.8  # each action works only on its own reason
    eff[3, :] = eff_escalate
    return cost.CostParams(
        reasons=REASONS,
        actions=ACTING,
        rate_bp={"equity": 1.0},
        days_late=np.ones(4),  # equal loss per reason
        fixed_cost=0.0,
        eff=eff,
        cost_eur=np.full(4, 20.0),  # equal costs
        cost_bp=np.zeros(4),
        hours=np.array([0.25, 0.25, 0.25, 0.25]),
    )


def test_prop2_agree_when_the_conditions_hold():
    p = _prop2_params(eff_escalate=0.0)  # escalation not used
    rng = np.random.default_rng(0)
    q = rng.dirichlet(np.ones(4), size=500)
    res = cost.compute(np.full(500, 50e6), ["equity"] * 500, np.full(500, 0.5), q, p)
    dec = decision.decide(
        np.full(500, 1e6), np.full(500, 0.5), np.zeros(500, bool), np.ones(500, bool),
        np.full(500, "medium", dtype=object), q.argmax(1), res.nb, res.ep,
        dec_params(), decision.VARIANTS["A6"],
    )  # fmt: skip
    acting = dec["action"] != "no_action"
    assert acting.all()
    own = q[:, :3].argmax(1)  # the most likely reason among those with their own action
    assert (dec["action"].to_numpy() == np.asarray(ACTING, dtype=object)[own]).all()


def test_prop2_disagree_when_the_cause_is_uncertain():
    p = _prop2_params(eff_escalate=0.5)
    q = np.array([[0.30, 0.25, 0.25, 0.20]])  # no reason is clearly most likely
    res = cost.compute([5e6], ["equity"], [0.5], q, p)
    dec = decision.decide(
        np.array([1e6]), np.array([0.5]), np.array([False]), np.array([True]),
        np.array(["medium"], dtype=object), np.array([0]), res.nb, res.ep, dec_params(),
    )  # fmt: skip
    naive = ACTING[0]  # the action of the most likely reason: fix_ssi
    assert dec["action"].iloc[0] == "escalate" != naive
    assert res.nb[0, ESC] > res.nb[0, 0]


# --------------------------------------------------------------------------------------
# capacity
# --------------------------------------------------------------------------------------
def test_greedy_never_exceeds_capacity_and_skips_items_that_do_not_fit():
    rng = np.random.default_rng(1)
    for _ in range(200):
        h = rng.choice([0.25, 0.5], size=rng.integers(0, 40))
        cap = float(rng.uniform(0, 6))
        take = capacity.greedy_fill(h, cap)
        assert h[take].sum() <= cap + 1e-9
    take = capacity.greedy_fill(np.array([0.5, 0.5, 0.25]), 0.75)
    assert take.tolist() == [True, False, True]  # skip and keep going


def _queue_frame(tier, hours, nb, rank_value):
    return pd.DataFrame({"tier": tier, "hours": hours, "nb_chosen": nb, "rank_value": rank_value})


def test_tier1_comes_first_then_value_per_hour():
    dec = _queue_frame(
        tier=[2, 1, 2, 0, 1], hours=[0.25, 0.5, 0.25, 0.0, 0.5],
        nb=[100, 5, 50, 0, 9], rank_value=[400, 10, 200, np.nan, 18],
    )  # fmt: skip
    ep = np.array([0, 10.0, 0, 0, 90.0])
    order = capacity.queue_order(np.zeros(5, int), dec["tier"], ep, dec["rank_value"], np.arange(5))
    assert order.tolist() == [4, 1, 0, 2]  # tier 1 by EP, then V; no_action never queued
    sel, days = capacity.prioritise(dec, np.zeros(5, int), np.array([200]), [0.02], 0.25,
                                    np.arange(5), ep)  # fmt: skip
    # capacity 0.02 x 200 x 0.25 = 1 h: both tier-1 items (1 h) fill it
    assert sel["selected_2pct"].tolist() == [False, True, False, False, True]
    assert days["hours_used"].iloc[0] == pytest.approx(1.0)
    assert days["count_k"].iloc[0] == 4
    assert sel["selected_count_2pct"].sum() == 4 and sel["queue_rank"].tolist() == [3, 2, 4, 0, 1]


def test_count_k():
    assert capacity.count_k(0.02, 5910) == 119
    assert capacity.count_k(0.02, 100) == 2


def test_exact_at_least_greedy_and_proposition3():
    rng = np.random.default_rng(2)
    for _ in range(50):
        n = int(rng.integers(1, 60))
        h = rng.choice([0.25, 0.5], size=n)
        nb = rng.lognormal(3, 1.5, size=n)
        cap = float(rng.uniform(0.25, 8))
        order = np.argsort(-(nb / h), kind="stable")
        g = capacity.greedy_fill(h[order], cap)
        x, _ = capacity.exact_fill(nb[order], h[order], cap)
        g_nb, x_nb = nb[order][g].sum(), nb[order][x].sum()
        assert x_nb >= g_nb - 1e-6
        assert g_nb >= x_nb - nb.max() - 1e-6  # Proposition 3
        assert h[order][x].sum() <= cap + 1e-9


def test_exact_vs_greedy_table():
    dec = _queue_frame(tier=[2, 2, 2, 1], hours=[0.5, 0.25, 0.25, 0.5],
                       nb=[30, 20, 19, 1], rank_value=[60, 80, 76, 5])  # fmt: skip
    t = capacity.exact_vs_greedy(dec, np.zeros(4, int), np.array([200]), 0.02, 0.25,
                                 np.arange(4), np.array([0, 0, 0, 7.0]))  # fmt: skip
    r = t.iloc[0]
    assert r["hours_left_after_tier1"] == pytest.approx(0.5)
    assert r["greedy_nb"] == 39 and r["exact_nb"] == 39 and r["prop3_ok"]


# --------------------------------------------------------------------------------------
# break-even values (N5)
# --------------------------------------------------------------------------------------
def _worked() -> cost.CostParams:
    eff = np.zeros((4, 4))
    eff[0, 0] = 0.8
    return cost.CostParams(
        reasons=REASONS, actions=ACTING, rate_bp={"equity": 1.0},
        days_late=np.array([2.0, 1.0, 1.0, 1.0]), fixed_cost=0.0, eff=eff,
        cost_eur=np.array([20.0, 50.0, 10.0, 50.0]), cost_bp=np.zeros(4),
        hours=np.array([0.25, 0.5, 0.25, 0.5]),
    )  # fmt: skip


def test_worked_example_break_even():
    p = _worked()
    be_n, be_p = explain.break_even([5e6], ["equity"], [0.30], [[0.70, 0.05, 0.10, 0.15]], p)
    assert be_n[0, 0] == pytest.approx(595_238.1, abs=1)
    assert be_p[0, 0] == pytest.approx(0.0357, abs=1e-4)
    assert math.isinf(be_n[0, 1]) and math.isinf(be_p[0, 1])  # no effect on any reason


def test_nb_is_zero_at_both_break_even_values(cfg):
    p = cost.CostParams.from_config(cfg)
    rng = np.random.default_rng(3)
    n = 200
    notional = rng.lognormal(15, 1.5, n)
    asset = rng.choice(list(p.rate_bp), n)
    pf = rng.uniform(0.01, 0.9, n)
    q = rng.dirichlet(np.ones(4), n)
    be_n, be_p = explain.break_even(notional, asset, pf, q, p)
    for i in range(n):
        for j in range(4):
            if np.isfinite(be_n[i, j]) and be_n[i, j] > 0:
                nb = cost.compute([be_n[i, j]], [asset[i]], [pf[i]], q[i : i + 1], p).nb[0, j]
                assert abs(nb) < 0.01
            if np.isfinite(be_p[i, j]):
                nb = cost.compute([notional[i]], [asset[i]], [be_p[i, j]], q[i : i + 1], p).nb
                assert abs(nb[0, j]) < 0.01
        ref = explain.scalar_break_even(notional[i], asset[i], pf[i], q[i], p)
        for j, a in enumerate(ACTING):
            assert ref[a][0] == pytest.approx(be_n[i, j], rel=1e-9)
            assert ref[a][1] == pytest.approx(be_p[i, j], rel=1e-9)


def test_no_action_sentence():
    names, low, texts = explain.no_action_texts(np.array([[5.9e6, np.inf, 8e6, 7e6]]), ACTING)
    assert names[0] == "fix_ssi" and low[0] == 5.9e6
    assert texts[0] == "Fix SSI would start to pay at a notional of about €5.9M"
    _, _, t2 = explain.no_action_texts(np.full((1, 4), np.inf), ACTING)
    assert t2[0].startswith("No action pays")


# --------------------------------------------------------------------------------------
# the engine end to end on toy trades
# --------------------------------------------------------------------------------------
def _toy_trades(n: int = 300, seed: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    q = rng.dirichlet(np.ones(4) * 0.7, n)
    feats = ["ssi_match_status", "chain_depth", "cpty_fail_rate_30d", "is_period_end"]
    df = pd.DataFrame(
        {
            "trade_id": np.arange(n) + 1000,
            "settle_date": pd.to_datetime("2025-07-01")
            + pd.to_timedelta(rng.integers(0, 3, n), unit="D"),
            "notional": rng.lognormal(16, 1.5, n),
            "asset_class": rng.choice(["equity", "corporate_bond", "government_bond"], n),
            "p_fail_final": rng.beta(0.6, 4, n),
            "cold_start": rng.random(n) < 0.05,
            "model_used": "xgb",
            "ssi_match_status": rng.choice(["match", "mismatch", "missing"], n),
            "obligation_coverage_ratio": rng.uniform(0.5, 1.5, n),
        }
    )
    for j, r in enumerate(REASONS):
        df[f"p_reason_{r}"] = q[:, j]
    for k in (1, 2, 3):
        df[f"shap_top{k}_feature"] = rng.choice(feats, n)
        df[f"shap_top{k}_contrib"] = rng.normal(0, 1, n)
    return df.sort_values(["settle_date", "trade_id"]).reset_index(drop=True)


@pytest.fixture()
def ctx(cfg):
    kept = (
        Rule("SSI_STATUS", "all", (Clause("ssi_match_status", "in", ["mismatch", "missing"]),),
             cause="ssi_problem"),
        Rule("SHORT_COVERAGE", "all", (Clause("obligation_coverage_ratio", "<", 1.0),),
             cause="shortfall"),
    )  # fmt: skip
    budgets, ref = capacity.params_from_config(cfg)
    return engine.EngineContext(
        reasons=REASONS,
        p_col="p_fail_final",
        kept=kept,
        cost=cost.CostParams.from_config(cfg),
        conf=confidence.ConfidenceParams.from_config(cfg),
        dec=decision.DecisionParams.from_config(cfg, hv_limit=30e6),
        budgets=tuple(budgets),
        ref_hours=ref,
        day_col="settle_date",
    )


def test_engine_end_to_end_is_deterministic_and_within_capacity(ctx):
    df = _toy_trades()
    a, days_a = engine.run_engine(df, ctx)
    b, days_b = engine.run_engine(df.copy(), ctx)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(days_a, days_b)
    assert len(a) == len(df) and set(a["reason_code"]) <= set(decision.REASON_CODES)
    assert (days_a["hours_used"] <= days_a["capacity_h"] + 1e-9).all()
    na = a["action"] == "no_action"
    assert (a.loc[na, "tier"] == 0).all() and not a.loc[na, "selected_5pct"].any()
    assert (a.loc[na, "explain_no_action"] != "").all()
    assert a.loc[a["rules_fired"].str.contains("SSI_STATUS"), "rules_fired"].size > 0
    for v in decision.VARIANTS:
        out, d = engine.run_engine(df, ctx, v)
        assert (out["variant"] == v).all() and (d["hours_used"] <= d["capacity_h"] + 1e-9).all()


def test_engine_refuses_labels(ctx):
    from settlefail.stage2.io import LabelFirewallError

    df = _toy_trades().assign(**{"fail" + "ed": 0})
    with pytest.raises(LabelFirewallError):
        engine.run_engine(df, ctx)
