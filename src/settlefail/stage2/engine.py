"""Components 1-5 on a frame of trades -> decisions (label-free).

``run_engine(df, ctx, variant)`` takes the engine inputs of a period (``io.load_period``: the
Stage 1 contract columns plus the 20 features, never a label) and returns one row per trade:

- the kept rules that fire, the confidence level and its parts;
- EP, and NB and V for each acting action;
- the break-even notional and P(fail) of each acting action (and the no_action sentence);
- the chosen action, the reason code, its NB and V, the tier and ``needs_review``;
- for each budget: whether the trade is selected (hours budget, and the count check) and its
  rank in the day's queue;

plus a per-day, per-budget capacity summary. Everything is vectorised except the per-day greedy
fill.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from settlefail.config import Config
from settlefail.stage2 import capacity, confidence, cost, decision, explain, io
from settlefail.stage2 import rules as R
from settlefail.stage2.config import s2

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class EngineContext:
    """Everything the engine needs besides the trades (fixed before any period is scored)."""

    reasons: tuple[str, ...]
    p_col: str
    kept: tuple[R.Rule, ...]
    cost: cost.CostParams
    conf: confidence.ConfidenceParams
    dec: decision.DecisionParams
    budgets: tuple[float, ...]
    ref_hours: float
    day_col: str

    @classmethod
    def from_config(cls, cfg: Config, hv_limit: float | None = None) -> EngineContext:
        kept, _ = R.load_kept(cfg)
        hv = io.high_value_limit(cfg) if hv_limit is None else float(hv_limit)
        budgets, ref_hours = capacity.params_from_config(cfg)
        return cls(
            reasons=tuple(cfg["targets"]["reason_classes"]),
            p_col=s2(cfg)["inputs"]["p_fail_column"],
            kept=tuple(kept),
            cost=cost.CostParams.from_config(cfg),
            conf=confidence.ConfidenceParams.from_config(cfg),
            dec=decision.DecisionParams.from_config(cfg, hv),
            budgets=tuple(budgets),
            ref_hours=ref_hours,
            day_col=io.day_col(cfg),
        )


def engine_dir(cfg: Config):
    return io.out_dir(cfg) / "engine"


def fired_ids(fires: pd.DataFrame) -> np.ndarray:
    """';'-joined ids of the rules that fire on each row ('' if none)."""
    out = pd.Series("", index=fires.index, dtype=object)
    for rid in fires.columns:
        f = fires[rid].to_numpy(dtype=bool)
        out = out.where(~f, out + ";" + rid)
    return out.str.lstrip(";").to_numpy(dtype=object)


def run_engine(
    df: pd.DataFrame, ctx: EngineContext, variant: str | decision.Variant = "full"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Decisions for every trade of ``df`` and the per-day capacity summary."""
    io.assert_no_labels(df, "engine")
    var = decision.VARIANTS[variant] if isinstance(variant, str) else variant
    q = cost.reason_matrix(df, ctx.reasons)
    p = df[ctx.p_col].to_numpy(dtype=np.float64)
    notional = df["notional"].to_numpy(dtype=np.float64)
    asset = df["asset_class"].astype(str).to_numpy()

    kept = list(ctx.kept)
    fires = R.fire_matrix(df, kept) if kept else pd.DataFrame(index=df.index)
    rule_flags = confidence.cause_flags(fires, kept, ctx.reasons)
    any_rule = rule_flags.any(axis=1)
    if not var.use_rules:
        any_rule = np.zeros(len(df), dtype=bool)
    conf = confidence.score_confidence(
        q,
        rule_flags,
        confidence.shap_flags(df, ctx.conf),
        ctx.conf,
        use_rules=var.use_rules,
        use_scorer=var.use_scorer,
    )
    params = ctx.cost.with_(unit_money=var.unit_money)
    res = cost.compute(notional, asset, p, q, params)
    r1 = np.array([ctx.reasons.index(r) for r in conf["r1"]], dtype=np.int64)
    dec = decision.decide(
        notional,
        p,
        df["cold_start"].to_numpy(dtype=bool),
        any_rule,
        conf["confidence"].to_numpy(),
        r1,
        res.nb,
        res.ep,
        ctx.dec,
        var,
    )
    be_n, be_p = explain.break_even(notional, asset, p, q, ctx.cost)
    be_action, be_low, texts = explain.no_action_texts(be_n, ctx.cost.actions)
    is_na = dec["action"].to_numpy() == decision.NO_ACTION
    day, uniq = io.day_index(df, ctx.day_col)
    n_day = np.bincount(day, minlength=len(uniq))
    sel, days = capacity.prioritise(
        dec, day, n_day, ctx.budgets, ctx.ref_hours, df["trade_id"].to_numpy(), res.ep
    )
    days.insert(1, "date", uniq[days["day"].to_numpy()])

    out = pd.DataFrame(
        {
            "trade_id": df["trade_id"].to_numpy(),
            ctx.day_col: df[ctx.day_col].to_numpy(),
            "notional": notional,
            "asset_class": asset,
            "p_fail": p,
            "cold_start": df["cold_start"].to_numpy(dtype=bool),
            "model_used": df["model_used"].to_numpy() if "model_used" in df else None,
            "rules_fired": fired_ids(fires) if kept else "",
        }
    )
    out = pd.concat([out, conf.reset_index(drop=True)], axis=1)
    frame = res.frame()
    keep_cols = ["ep"] + [f"nb_{a}" for a in res.actions] + [f"v_{a}" for a in res.actions]
    out = pd.concat([out, frame[keep_cols]], axis=1)
    for i, a in enumerate(ctx.cost.actions):
        out[f"be_notional_{a}"] = be_n[:, i]
        out[f"be_p_{a}"] = be_p[:, i]
    out = pd.concat([out, dec.reset_index(drop=True), sel], axis=1)
    out["explain_no_action"] = np.where(is_na, np.asarray(texts, dtype=object), "")
    out["be_min_action"] = np.where(is_na, be_action, "")
    out["be_min_notional"] = np.where(is_na, be_low, np.nan)
    out["variant"] = var.name
    return out, days


def engine_summary(dec: pd.DataFrame) -> pd.DataFrame:
    """Decisions by reason code and action, with the needs_review count (label-free)."""
    g = dec.groupby(["reason_code", "action"], observed=True)
    out = pd.DataFrame(
        {
            "trades": g.size(),
            "needs_review": g["needs_review"].sum(),
            "mean_p_fail": g["p_fail"].mean(),
            "mean_nb_chosen_eur": g["nb_chosen"].mean(),
        }
    ).reset_index()
    out["share"] = out["trades"] / len(dec)
    return out
