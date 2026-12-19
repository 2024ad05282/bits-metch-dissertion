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


# --------------------------------------------------------------------------------------
# pre-registration (spec rule 5, checkpoint 2)
# --------------------------------------------------------------------------------------
HYPOTHESES = [
    ("RH1 (primary)", "At the 2% budget, the engine's daily penalty avoided is higher than "
     "risk-only ranking's."),
    ("RH2", "Choosing the action by expected value gives a higher daily net saving than choosing "
     "the action of the most likely reason (full engine vs ablation A4, 2% budget)."),
    ("RH3", "Within the same hours, ranking by net benefit per hour gives a higher daily net "
     "saving than ranking by net benefit (full engine vs ablation A5, 2% budget)."),
    ("RH4 (reject option)", "Among failed trades, the model's most likely reason is right less "
     "often on trades escalated by decision rules 3–4 than on trades decided by rule 6."),
    ("RH5", "Among failed trades, reason accuracy rises from low to medium to high confidence. It "
     "is also higher when the kept rules agree with the model than when they conflict."),
    ("RH6 (robustness)", "In misspecified mode (the engine keeps the frozen assumptions, and only "
     "the simulator changes them), the engine's daily penalty avoided at 2% stays above "
     "risk-only's in each of the eight ±50% scenarios."),
]  # fmt: skip

FAMILIES = [
    ("RH1 (single test, no correction)", "RH1",
     "Engine − risk-only, daily penalty avoided at the 2% budget; Wilcoxon signed-rank test "
     "across test settlement days (two-sided, zero differences dropped)."),
    ("Ablation family (Holm over 6)", "RH2 = A4 row, RH3 = A5 row",
     "Full engine − ablation A1 … A6, daily net saving at the 2% budget; one Wilcoxon "
     "signed-rank test across test days per ablation (two-sided)."),
    ("Family D (Holm over 3)", "RH4, RH5",
     "(1) RH4: reason accuracy (top reason = true reason) of failed trades escalated by rules 3–4 "
     "vs decided by rule 6, chi-square test on the 2×2 table (Fisher's exact test when an "
     "expected count is below 5); (2) RH5 trend: Cochran–Armitage trend test of reason accuracy "
     "over low < medium < high confidence; (3) RH5 agree vs conflict: chi-square test on the 2×2 "
     "table (Fisher's exact test when an expected count is below 5)."),
    ("Family E (Holm over 8)", "RH6",
     "Engine − risk-only, daily penalty avoided at 2% in misspecified mode, for each of the eight "
     "scenarios (penalty rate, days late, action cost, effectiveness, each × 0.5 and × 1.5); one "
     "Wilcoxon signed-rank test across test days per scenario (two-sided)."),
]  # fmt: skip

ABLATIONS = [
    ("A1", "no evidence rules", "rule support is always none; decision rule 4 off"),
    ("A2", "no confidence scorer", "every trade is medium; decision rule 3 off"),
    ("A3", "no cost calculator", "every loss set to 1 and every action cost to 0, so values and "
     "ranking ignore money (the simulator still counts real money)"),
    ("A4", "the action of the most likely reason", "decision rules 2 and 6 both use the action "
     "mapped from the most likely reason and that action's NB (rule 2: no_action if that NB ≤ 0; "
     "rule 6: that action, ranked by its V) instead of the highest NB over the four actions; the "
     "money calculation and the escalation rules 1, 3, 4 and 5 stay as in the full engine"),
    ("A5", "rank by NB", "within the hours budget, rank by NB instead of NB per hour (tiers kept)"),
    ("A6", "no escalation rules", "decision rules 1, 3, 4 and 5 off (rule 6 may still choose "
     "escalate by value)"),
]  # fmt: skip


def prereg_path(cfg: Config, draft: bool) -> Path:
    if draft or cfg.mode != "full":
        return cfg.outputs_dir / "stage2" / "stage2_preregistration_draft.md"
    return cfg.root / "docs" / "stage2_preregistration.md"


def render_preregistration(cfg: Config, check: pd.DataFrame, extra: dict, status: str) -> str:
    """Everything that is pre-registered (spec rule 5), with the config hash."""
    from settlefail.stage2 import rules as R
    from settlefail.stage2.config import prereg_files

    s = s2(cfg)
    raw = R.load_rules_file(cfg)
    ev = R.evidence_rules(cfg, raw)
    keep = R.keep_criteria(cfg, raw)
    files = prereg_files(cfg)
    rule_tab = R.rules_table(ev)
    chk = check[["id", "values_missing_in_train", "train_trades_fired", "train_share_fired"]]
    static = pd.DataFrame(
        [{"priority": r.priority, "action": r.action, "condition": r.text()}
         for r in R.static_rules(cfg)]
    )  # fmt: skip
    esc, conf, tun = s["escalation"], s["confidence"], s["tuning"]
    hyp = pd.DataFrame(HYPOTHESES, columns=["hypothesis", "statement"])
    fam = pd.DataFrame(FAMILIES, columns=["family", "hypotheses", "test"])
    abl = pd.DataFrame(ABLATIONS, columns=["ablation", "name", "definition"])
    thr = check.attrs.get("thresholds", {})
    lines = [
        "# Stage 2 pre-registration",
        "",
        f"**Status:** {status}",
        "",
        f"*Generated by `python -m settlefail.cli stage2-prereg` from {', '.join(f'`{f}`' for f in files)} "
        f"and the train features only (no label was read). Pre-registration hash (SHA-256 of "
        f"those files, LF line endings): `{file_hash(cfg, *files)}`.*",
        "",
        "Spec rule 5: these items are fixed before any label-based Stage 2 run. Any later change "
        "is a deviation, logged in `docs/decisions.md` with its reason, and the results of this "
        "pre-registered version stay in the reports. The test families never change after any "
        "test result has been seen. In the mid-term scope the hypotheses get previews on "
        "`s2_tune` only, never verdicts; they are tested once on test in the final.",
        "",
        *(_checkpoint_section(extra) if extra.get("approved") else []),
        "## 1. Evidence rules (component 1)",
        "",
        "Written from general settlement-operations practice (never from the generator or the "
        "`truth/` folder). A comparison with a null value is false; `isnull` tests nulls "
        "explicitly. `{quantile: q}` values are resolved on the train feature distribution "
        "(train rows, nulls ignored).",
        "",
        df_to_markdown(rule_tab),
        "**Keep criteria** (applied on train, months 1–16; all three must hold; val_tune only "
        "reports stability and never re-selects rules):",
        "",
        f"- fired fails ≥ {keep['min_fired_fails']};",
        f"- Wilson 95% lower bound of cause precision ≥ {keep['min_precision_lower']:g};",
        f"- that lower bound ÷ the cause's base share among train fails ≥ "
        f"{keep['min_lift_lower']:g}.",
        "",
        f"Note: on this data the cause base shares among train fails are "
        f"{extra['base_share_min']:.1%}–{extra['base_share_max']:.1%} (Stage 1's "
        f"`reports/tables/split_summary.csv`), so a precision lower bound ≥ "
        f"{keep['min_precision_lower']:g} already implies a lift of at least "
        f"{keep['min_precision_lower'] / extra['base_share_max']:.2f}: the lift criterion "
        f"cannot bind on its own here. It is kept unchanged (checkpoint 2).",
        "",
        "Validation also reports support, fail rate when the rule fires vs not and its lift, cause "
        "coverage, and a chi-square test of rule firing × fail reason among failed train trades "
        "with Cramér's V and Holm correction across the rules.",
        "",
        "### Label-free data check (train features only)",
        "",
        "Every category value used by a rule exists in the train data (an empty "
        "`values_missing_in_train` cell). Resolved thresholds: "
        + (", ".join(f"`{k}` = {v:.4f}" for k, v in thr.items()) or "none")
        + f". High-value limit (decision rule 1): the {esc['high_value_notional_quantile']:g} "
        f"quantile of train notional = EUR {extra['high_value_limit']:,.0f}.",
        "",
        df_to_markdown(chk),
        "## 2. Cost model and assumptions (component 3)",
        "",
        "Every value, unit, source and sensitivity range is in `docs/stage2_assumptions.md` "
        "(generated from `configs/stage2.yaml`). Money figures are simulated expected values "
        "under these assumptions; on synthetic data they are upper bounds.",
        "",
        "## 3. Confidence and escalation settings (components 2 and 4)",
        "",
        f"- Points: rule agree {conf['points']['rule_agree']:+d}, rule conflict "
        f"{conf['points']['rule_conflict']:+d}, SHAP agree {conf['points']['shap_agree']:+d}, "
        f"SHAP conflict {conf['points']['shap_conflict']:+d}; +1 if the top-two reason margin "
        f"≥ {conf['margin_high']:g}, −1 if it is < {conf['margin_low']:g}.",
        f"- Levels: high if score ≥ {conf['high_min_score']}, medium if ≥ "
        f"{conf['medium_min_score']}, otherwise low.",
        f"- Escalation: high value = notional ≥ the {esc['high_value_notional_quantile']:g} "
        f"quantile of train notional **and** P(fail) ≥ {esc['high_value_min_p_fail']:g}; "
        f"unexplained risk = P(fail) ≥ {esc['unexplained_min_p_fail']:g} with no kept rule "
        f"firing; cold-start escalation {'on' if esc['cold_start_enabled'] else 'off'}.",
        "- Decision table (first match wins): 1 `ESC_HIGH_VALUE` (tier 1); 2 `NA_NOT_WORTH` "
        "(highest NB ≤ 0); 3 `ESC_LOW_CONFIDENCE` (low confidence, NB_escalate > 0); 4 "
        "`ESC_UNEXPLAINED_RISK`; 5 `ESC_COLD_START`; 6 `ACT_BEST_VALUE` (highest NB).",
        f"- Capacity: H_day = budget × n_day × {s['capacity']['reference_hours_per_review']:g} "
        f"h for budgets {', '.join(f'{100 * b:g}%' for b in s['capacity']['budgets'])} "
        f"(primary {100 * s['capacity']['primary_budget']:g}%); tier 1 first by EP, then V = "
        "NB / hours; greedy fill; count-budget check k = ⌈b × n_day⌉.",
        f"- Engine input: `{s['inputs']['p_fail_column']}`; the flagged population F of the "
        f"classification view uses Stage 1's F1-max threshold for it "
        f"({extra['flagged_threshold']:.6f}).",
        "",
        "## 4. Tuning grid (used in the final, on `s2_tune` only)",
        "",
        f"- Objective: `{tun['objective']}`, with at most "
        f"{100 * float(tun['max_escalation_share']):g}% of reviewed trades escalated.",
        f"- `high_value_notional_quantile` ∈ {tun['grid']['high_value_notional_quantile']}; "
        f"`unexplained_min_p_fail` ∈ {tun['grid']['unexplained_min_p_fail']}; "
        f"(`margin_high`, `margin_low`) ∈ {tun['grid']['margin_high_low']}.",
        "- The mid-term uses the default values above; nothing is tuned in this scope.",
        "",
        "## 5. Baselines",
        "",
        "Same days, same hour budgets, same Stage 1 outputs. Risk-only: P(fail) order, action of "
        "the most likely reason. Static rules (below): rule priority, then a seeded random order "
        f"(seeds {s['static_rules']['tie_break_seeds']}, averaged), no P(fail) and no notional; "
        "trades where no rule fires are not queued. Multi-class XGBoost: 1 − P(no_action) order, "
        "the most likely of the four acting classes (trained on train with balanced weights, "
        f"{s['multiclass_xgb']['optuna_trials']} Optuna trials on val_tune log loss, 20 features "
        "only). Expected-loss (extra): EP order, action of the most likely reason. Random (floor): "
        "seeded random order (same seeds, averaged). Oracle (ceiling, uses labels): failing "
        "trades with a positive (E × L − K), ordered by (E × L − K) / hours, correct action.",
        "",
        df_to_markdown(static),
        "## 6. Research hypotheses (section 0.1 of the spec)",
        "",
        df_to_markdown(hyp),
        "A hypothesis is **supported** if its Holm-adjusted p < 0.05 (RH1: its own p) and the "
        "effect goes in the predicted direction (for the day-level tests, the mean daily "
        "difference has the predicted sign; for RH6, in all eight scenarios). Otherwise it is "
        "**not supported**, and the report says whether the effect went the other way.",
        "",
        "## 7. Test families (final; α = 0.05, Holm within each family)",
        "",
        df_to_markdown(fam),
        "Ablations (each differs from the full engine in one component):",
        "",
        df_to_markdown(abl),
        "Trade-level tests (family D) treat failed trades as independent; the report says so. "
        "Day-level effects also get day-bootstrap 95% CIs (settlement days resampled within "
        "calendar months, as in Stage 1).",
        "",
        "## 8. Propositions and their checks",
        "",
        "- Proposition 2 (the naive rule is a special case): two toy unit tests (agree; disagree "
        "with an uncertain cause, where escalation wins).",
        "- Proposition 3 (greedy bound): on every `s2_tune` day and budget, greedy ≥ exact optimum "
        "− the largest NB among the non-tier-1 candidates (exact = `scipy.optimize.milp`); a "
        "failure means a bug.",
        "",
        "## 9. Mid-term analysis plan (`s2_tune`, preliminary)",
        "",
        f"Default parameters only; every result labelled PRELIMINARY; effect sizes with "
        f"day-bootstrap 95% CIs (B = {s['stats']['bootstrap_B']} in full mode); every p-value "
        "indicative; no hypothesis gets a verdict.",
        "",
    ]
    return "\n".join(lines)


def _checkpoint_section(extra: dict) -> list[str]:
    a = extra["audit_null"]
    return [
        f"## 0. Decisions at checkpoint 2 ({extra['approved']})",
        "",
        "The student approved the draft with these decisions (also in `docs/decisions.md`, D-057):",
        "",
        '1. **UNM_NO_CONFIRM removed** before any validation. Its own rationale said "keep only '
        'if the Stage 1 audit shows that a null means this"; the audit does not: train fail rate '
        f"{a['fail_rate_null']:.2%} with a null `hours_to_confirmation` vs "
        f"{a['fail_rate_not_null']:.2%} without (difference {a['difference']:+.4f} "
        f"[{a['diff_lo']:+.4f}, {a['diff_hi']:+.4f}], p = {a['p']:.2f}; "
        "`reports/tables/audit_missing_vs_fail.csv`). The static-rules baseline keeps its "
        "`hours_to_confirmation isnull` condition exactly as in the spec.",
        "2. **Ablation A4** as defined in section 7.",
        "3. **Test details:** two-sided tests, with the direction checked by the mean daily "
        "difference; Fisher's exact test when an expected count is below 5; RH6 supported only if "
        "all eight scenarios pass after Holm.",
        "4. **Keep criteria unchanged**, with the note in section 1.",
        "5. Everything else as shown in the draft: the other 12 rules, the assumptions, the "
        "confidence and escalation settings, the tuning grid, RH1–RH6 and the test families.",
        "",
    ]


def write_preregistration(cfg: Config, check, extra: dict, draft: bool) -> Path:
    status = (
        "DRAFT for the student's review at checkpoint 2: nothing is pre-registered yet."
        if draft
        else "pre-registered: the student approved this version at checkpoint 2; committed and "
        "tagged `stage2-prereg` before any label-based Stage 2 run."
    )
    return write_text(prereg_path(cfg, draft), render_preregistration(cfg, check, extra, status))


# --------------------------------------------------------------------------------------
# decision table (Phase 3)
# --------------------------------------------------------------------------------------
DECISION_MERMAID = """```mermaid
flowchart TD
    T["Trade: P(fail), reason mix q, notional, kept rules, confidence"] --> R1{"1: notional ≥ high-value limit<br/>and P(fail) ≥ {hv_p}?"}
    R1 -- yes --> E1["escalate, tier 1<br/>ESC_HIGH_VALUE"]
    R1 -- no --> R2{"2: highest NB of the<br/>four actions ≤ 0?"}
    R2 -- yes --> NA["no_action<br/>NA_NOT_WORTH"]
    R2 -- no --> R3{"3: confidence low<br/>and NB_escalate > 0?"}
    R3 -- yes --> E3["escalate<br/>ESC_LOW_CONFIDENCE"]
    R3 -- no --> R4{"4: P(fail) ≥ {un_p}, no kept rule fires,<br/>NB_escalate > 0?"}
    R4 -- yes --> E4["escalate<br/>ESC_UNEXPLAINED_RISK"]
    R4 -- no --> R5{"5: cold start<br/>and NB_escalate > 0?"}
    R5 -- yes --> E5["escalate<br/>ESC_COLD_START"]
    R5 -- no --> A6["action with the highest NB<br/>ACT_BEST_VALUE<br/>needs_review if confidence is low"]
```"""


def decision_table_path(cfg: Config) -> Path:
    if cfg.mode == "full":
        return cfg.root / "docs" / "stage2_decision_table.md"
    return cfg.outputs_dir / "stage2" / "stage2_decision_table.md"


def decision_table_frame(cfg: Config, hv_limit: float) -> pd.DataFrame:
    """The decision table (#, condition, decision, reason code) with the config values filled in."""
    from settlefail.stage2.decision import DECISION_TABLE

    e = s2(cfg)["escalation"]
    vals = {
        "hv_limit": f"EUR {hv_limit:,.0f}, the q{e['high_value_notional_quantile']:g} of train "
        "notional",
        "high_value_min_p_fail": f"{e['high_value_min_p_fail']:g}",
        "unexplained_min_p_fail": f"{e['unexplained_min_p_fail']:g}",
        "cold_start_enabled": str(bool(e["cold_start_enabled"])).lower(),
    }
    return pd.DataFrame(
        [
            {"#": n, "condition": cond.format(**vals), "decision": d, "reason code": code}
            for n, cond, d, code in DECISION_TABLE
        ]
    )


def confidence_frame(cfg: Config) -> pd.DataFrame:
    """The confidence points and levels of component 2, from the config."""
    c = s2(cfg)["confidence"]
    pts = c["points"]
    return pd.DataFrame(
        [
            {"part": "rule support agree / conflict / none",
             "points": f"{pts['rule_agree']:+g} / {pts['rule_conflict']:+g} / 0"},
            {"part": "SHAP support agree / conflict / none",
             "points": f"{pts['shap_agree']:+g} / {pts['shap_conflict']:+g} / 0"},
            {"part": f"margin q(r1) − q(r2) ≥ {c['margin_high']:g} / < {c['margin_low']:g}",
             "points": "+1 / −1"},
            {"part": "level", "points": f"high if score ≥ {c['high_min_score']}, medium if ≥ "
             f"{c['medium_min_score']}, otherwise low"},
        ]
    )  # fmt: skip


def render_decision_table(cfg: Config, hv_limit: float) -> str:
    s = s2(cfg)
    e = s["escalation"]
    vals = {
        "high_value_min_p_fail": f"{e['high_value_min_p_fail']:g}",
        "unexplained_min_p_fail": f"{e['unexplained_min_p_fail']:g}",
    }
    table = decision_table_frame(cfg, hv_limit)
    conf = confidence_frame(cfg)
    cap = s["capacity"]
    lines = [
        "# Stage 2 decision table",
        "",
        f"*Generated from `src/settlefail/stage2/decision.py` and `{STAGE2_FILE}` by `python -m "
        "settlefail.cli stage2-docs`; do not edit by hand. Config file hash (SHA-256, LF line "
        f"endings): `{file_hash(cfg, STAGE2_FILE)[:16]}`.*",
        "",
        "NB is computed for the four acting actions (`docs/stage2_assumptions.md`), then the rules "
        "are applied in order and **the first match wins**. Every decision stores its reason code.",
        "",
        df_to_markdown(table),
        "- A low-confidence trade with NB_escalate ≤ 0 falls through to rule 6 and is marked "
        "`needs_review = true` (the agent layer of the final routes it to human approval).",
        "- Rule 1 also enforces the guardrail that a high-value trade is never closed as "
        '`no_action` automatically. Rule 2 is the proposal\'s "No action". Rules 1 and 3–5 are '
        "the explicit escalation logic. Rule 6 maximises net benefit.",
        "- Ties in NB go to the first action in the order "
        f"{', '.join(ACTING)}. Ties in the reason probabilities go to the first reason in the "
        "config order.",
        "",
        DECISION_MERMAID.replace("{hv_p}", vals["high_value_min_p_fail"]).replace(
            "{un_p}", vals["unexplained_min_p_fail"]
        ),
        "",
        "## Confidence score (input of rule 3)",
        "",
        df_to_markdown(conf),
        "## Capacity (after the decisions)",
        "",
        f"- Daily hours: H_day = budget × n_day × {cap['reference_hours_per_review']:g} h, for "
        f"budgets {', '.join(f'{b:.0%}' for b in cap['budgets'])} (primary "
        f"{cap['primary_budget']:.0%}).",
        "- Tier 1 (ESC_HIGH_VALUE) is queued first, by EP; then every other acting decision by "
        "V = NB / hours of its action (NB_escalate for rules 3–5). Greedy fill: take each item "
        "that fits in the hours left, skip the rest and keep going. no_action trades are never "
        "queued.",
        "- Count check: every review counts as one trade, k = ⌈budget × n_day⌉.",
        "",
        "## Ablation variants (pre-registered)",
        "",
        df_to_markdown(pd.DataFrame(ABLATIONS, columns=["id", "variant", "change"])),
    ]
    return "\n".join(lines)


def write_decision_table(cfg: Config, hv_limit: float) -> Path:
    return write_text(decision_table_path(cfg), render_decision_table(cfg, hv_limit))
