"""Generated Stage 2 documents (never edited by hand):

- ``docs/stage2_assumptions.md`` from ``configs/stage2.yaml`` (spec rule 7, Phase 1);
- ``docs/stage2_decision_table.md`` from the code and the config (Phase 3).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from settlefail.config import Config
from settlefail.stage2.config import ACTING, STAGE2_FILE, file_hash, s2, value
from settlefail.utils.io import df_to_markdown, write_text

SIMULATION_CAVEAT = (
    "Penalty avoided and fails prevented are **simulated expected values** under the assumptions "
    "in `docs/stage2_assumptions.md`, never observed outcomes: the dataset has no days-late, "
    "currency, action or penalty-mechanics data, and on synthetic data the absolute amounts are "
    "upper bounds."
)


def _fmt(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    return str(v)


def _range(v, sens: set[str], group: str, cap: float | None = None, factors=(0.5, 1.5)) -> str:
    if group not in sens:
        return "—"
    lo, hi = (float(v) * f for f in factors)
    if cap is not None:
        hi = min(hi, cap)
    note = " (capped at 1)" if cap is not None and float(v) * factors[1] > cap else ""
    return f"{lo:g} – {hi:g}{note}"


def assumption_rows(cfg: Config) -> pd.DataFrame:
    """parameter, value, unit, source, ±50% range of the final's sensitivity analysis."""
    s = s2(cfg)
    sens = set(s["sensitivity"]["groups"])
    f = tuple(float(x) for x in s["sensitivity"]["factors"])
    src = s["sources"]
    grid = s["tuning"]["grid"]
    rows: list[dict] = []

    def add(param, val, unit, source, rng="—"):
        rows.append(
            {"parameter": param, "value": _fmt(val), "unit": unit, "source": source, "range": rng}
        )

    m = s["money"]
    add("money.currency", value(m["currency"]), "—", m["currency"]["source"])
    add("money.bank_bears_penalty", value(m["bank_bears_penalty"]), "—",
        m["bank_bears_penalty"]["source"])  # fmt: skip
    add("money.fail_fixed_cost_eur", value(m["fail_fixed_cost_eur"]), "EUR per fail",
        m["fail_fixed_cost_eur"]["source"],
        "grid " + _fmt(s["sensitivity"]["fail_fixed_cost_eur"]))  # fmt: skip
    for ac, e in s["penalty_rate_bp_per_day"].items():
        add(f"penalty_rate_bp_per_day.{ac}", value(e), "bp of notional per business day",
            e["source"], _range(value(e), sens, "penalty_rate", factors=f))  # fmt: skip
    for r, e in s["days_late_by_reason"].items():
        add(f"days_late_by_reason.{r}", value(e), "business days", e["source"],
            _range(value(e), sens, "days_late", factors=f))  # fmt: skip
    for a, p in s["action_params"].items():
        add(f"action_params.{a}.hours", p["hours"], "analyst hours", p["source"])
        add(f"action_params.{a}.cost_eur", p["cost_eur"], "EUR per action", p["source"],
            _range(p["cost_eur"], sens, "action_cost", factors=f))  # fmt: skip
        add(f"action_params.{a}.cost_bp_notional", p["cost_bp_notional"], "bp of notional",
            p["source"], _range(p["cost_bp_notional"], sens, "action_cost", factors=f))  # fmt: skip
    for a in ACTING:
        for r, v in s["effectiveness"][a].items():
            add(f"effectiveness.{a}.{r}", v, "probability", src["effectiveness"],
                _range(v, sens, "effectiveness", cap=1.0, factors=f))  # fmt: skip
    cap = s["capacity"]
    add("capacity.budgets", cap["budgets"], "share of the day's trades", src["capacity"])
    add("capacity.primary_budget", cap["primary_budget"], "share of the day's trades",
        src["capacity"])  # fmt: skip
    add("capacity.reference_hours_per_review", cap["reference_hours_per_review"],
        "analyst hours per review", src["capacity"])  # fmt: skip
    esc = s["escalation"]
    add("escalation.high_value_notional_quantile", esc["high_value_notional_quantile"],
        "quantile of train notional", src["escalation"],
        "grid " + _fmt(grid["high_value_notional_quantile"]))  # fmt: skip
    add("escalation.high_value_min_p_fail", esc["high_value_min_p_fail"], "probability",
        src["escalation"])  # fmt: skip
    add("escalation.unexplained_min_p_fail", esc["unexplained_min_p_fail"], "probability",
        src["escalation"], "grid " + _fmt(grid["unexplained_min_p_fail"]))  # fmt: skip
    add("escalation.cold_start_enabled", esc["cold_start_enabled"], "—", src["escalation"])
    c = s["confidence"]
    for k, v in c["points"].items():
        add(f"confidence.points.{k}", v, "points", src["confidence"])
    pairs = grid["margin_high_low"]
    add("confidence.margin_high", c["margin_high"], "probability margin", src["confidence"],
        "grid " + _fmt([p[0] for p in pairs]) + " (paired with margin_low)")  # fmt: skip
    add("confidence.margin_low", c["margin_low"], "probability margin", src["confidence"],
        "grid " + _fmt([p[1] for p in pairs]) + " (paired with margin_high)")  # fmt: skip
    add("confidence.high_min_score", c["high_min_score"], "points", src["confidence"])
    add("confidence.medium_min_score", c["medium_min_score"], "points", src["confidence"])
    t1 = s["t_plus_1"]["effectiveness_multiplier"]
    add("t_plus_1.effectiveness_multiplier", value(t1), "factor", t1["source"])
    return pd.DataFrame(rows)


def assumptions_path(cfg: Config) -> Path:
    if cfg.mode == "full":
        return cfg.root / "docs" / "stage2_assumptions.md"
    return cfg.outputs_dir / "stage2" / "stage2_assumptions.md"


def render_assumptions(cfg: Config) -> str:
    rows = assumption_rows(cfg)
    s = s2(cfg)
    fmap = s["confidence"]["feature_cause_map"]
    fmap_rows = pd.DataFrame(
        [{"cause": cause, "features": ", ".join(feats)} for cause, feats in fmap.items()]
    )
    lines = [
        "# Stage 2 assumptions",
        "",
        f"*Generated from `{STAGE2_FILE}` by `python -m settlefail.cli stage2-docs`; do not edit "
        f"by hand. Config file hash (SHA-256, LF line endings): "
        f"`{file_hash(cfg, STAGE2_FILE)[:16]}`.*",
        "",
        f"> {SIMULATION_CAVEAT}",
        "",
        "The dataset has no days-late column (`settle_date` is the intended settlement date), no "
        "currency (notional is treated as EUR), no data on corrective actions, and its README "
        "lists penalty mechanics as out of scope. Each item below is therefore an assumption "
        'with a stated source. *Source* is a regulation citation, "assumption" or "to '
        "confirm\". *Range* is the ±50% range of the final's sensitivity analysis "
        f"(groups: {', '.join(s['sensitivity']['groups'])}), or the tuning grid where a value "
        'is tuned in the final; "—" means the value is not varied.',
        "",
        "Penalty rates: Commission Delegated Regulation (EU) 2017/389, as cited in the proposal. "
        "ESMA's technical advice of November 2024 proposed higher rates; no act amending "
        "2017/389 could be confirmed when the spec was written. **[STUDENT] check EUR-Lex "
        "before the final write-up** and update the config if an amendment applies. The ETF and "
        'repo rates are provisional ("to confirm").',
        "",
        "## Parameters",
        "",
        df_to_markdown(rows),
        "## Feature-to-cause map (confidence scorer)",
        "",
        f"Source: {s['sources']['confidence']}. Features not listed count as general risk.",
        "",
        df_to_markdown(fmap_rows),
        "## Formulas",
        "",
        "For a trade with notional N, asset class c, P = P(fail) and q_r = P(reason r | fail):",
        "",
        "- loss if it fails for reason r: L_r = N × rate_bp(c) × 1e-4 × D_r + fail_fixed_cost_eur",
        "- expected penalty with no action: EP = P × Σ_r q_r × L_r",
        "- expected penalty avoided by action a: EPA_a = P × Σ_r q_r × E[a, r] × L_r",
        "- action cost: K_a = cost_eur_a + N × cost_bp_notional_a × 1e-4",
        "- net benefit: NB_a = EPA_a − K_a; value per analyst hour: V_a = NB_a / hours_a",
        "- daily capacity: H_day = budget × n_day × reference_hours_per_review",
        "",
    ]
    return "\n".join(lines)


def write_assumptions(cfg: Config) -> Path:
    return write_text(assumptions_path(cfg), render_assumptions(cfg))
