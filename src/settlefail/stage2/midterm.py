"""The mid-term report, ``reports/midterm_report.md`` (Phase M5, spec section M5.7).

Built from saved artifacts only:

- Stage 1: the frozen full-mode tables in ``reports/tables`` and figures in ``reports/figures``
  (linked, never regenerated), ``outputs/stage1/schema.json`` and ``outputs/models/routing.json``.
- Stage 2: the tables and figures of this mode (``cfg.tables_dir``, ``cfg.figures_dir``), the
  preliminary facts ``outputs/stage2/preliminary/results.json``, ``rules_kept.json``, the engine
  decisions and the config (the generated ``docs/stage2_assumptions.md`` comes from it).

Every table carries an HTML comment that names its source file. No number is typed by hand.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from settlefail.config import Config
from settlefail.stage2.docs import (
    ABLATIONS,
    FAMILIES,
    HYPOTHESES,
    SIMULATION_CAVEAT,
    assumption_rows,
    confidence_frame,
    decision_table_frame,
)
from settlefail.stage2.report import (
    METHOD_LABELS,
    METHOD_ORDER,
    PRELIMINARY,
    _failed_criteria,
    _what_it_shows,
    ci_word,
    dec,
    diff_table,
    eur,
    eur_ci,
    num_ci,
    num_ci2,
    p_txt,
    pct,
    pct_ci,
    summary_table,
    thousands,
    yes,
)
from settlefail.utils.io import df_to_markdown, read_json, write_text

log = logging.getLogger(__name__)

TITLE = (
    "Risk, cost and capacity-aware corrective-action algorithm for settlement fails, with "
    "validated evidence rules and explicit escalation logic"
)
BANNER = (
    "Draft generated from project artifacts. The student reviews, verifies and rewrites it "
    "before submission."
)
ABSTRACT_MAX_WORDS = 250

ENGINE_MERMAID = """```mermaid
flowchart TD
    S1["Stage 1 contract (frozen): P(fail), P(reason | fail), SHAP top 3, cold start, notional, asset class, the 20 features"]
    S1 --> C1["1. Evidence rules (kept on train, Wilson CI)"]
    S1 --> C2["2. Confidence scorer (rules + SHAP + margin)"]
    S1 --> C3["3. Cost calculator: EP, NB and V per action"]
    C1 --> C2
    C1 --> C4["4. Decision table, first match wins: action + reason code"]
    C2 --> C4
    C3 --> C4
    C4 --> C5["5. Capacity prioritiser: hours budget, tier 1 by EP, then V, greedy fill"]
    C4 --> L["Decision log with break-even values"]
    C5 --> Q["Daily review queue"]
```"""

MODEL_NAMES = {
    "no_skill": "No-skill (train fail rate)",
    "lr": "Logistic regression",
    "xgb": "XGBoost",
    "tabpfn": "TabPFN, full-train context",
    "tabpfn_best": "TabPFN, best selected context",
    "routed": "Routed (`p_fail_final`, the Stage 2 input)",
}
PAIR_NAMES = {
    "tabpfn": "TabPFN, full-train context",
    "tabpfn_best": "TabPFN, best selected context",
    "xgb": "XGBoost",
    "lr": "Logistic regression",
    "routed": "Routed",
    "xgb_cal": "XGBoost (calibrated)",
    "tabpfn_cal": "TabPFN (calibrated)",
    "tabpfn_best_cal": "TabPFN, best context (calibrated)",
}
METRIC_NAMES = {"pr_auc": "PR-AUC", "brier": "Brier", "f1_max:f1": "F1 at the val_cal F1-max "
                "threshold", "roc_auc": "ROC-AUC"}  # fmt: skip
# the headline paired comparisons on test (model a, model b, metric)
KEY_PAIRS = (
    ("tabpfn", "xgb", "pr_auc"),
    ("tabpfn_best", "xgb", "pr_auc"),
    ("xgb", "lr", "pr_auc"),
    ("routed", "xgb_cal", "pr_auc"),
    ("tabpfn_cal", "xgb_cal", "brier"),
    ("tabpfn_cal", "xgb_cal", "f1_max:f1"),
)
CONTRIBUTIONS = (
    ("N1", "Action choice by expected value over the whole reason distribution, instead of "
     "\"most likely reason → its action\"", "built; previewed (ablation A4, Proposition 2 tests)",
     "RH2"),
    ("N2", "Prioritisation by net benefit per analyst hour within a hard daily hours budget (a "
     "knapsack)", "built; previewed (ablation A5, exact vs greedy, Proposition 3 check)", "RH3"),
    ("N3", "Explicit \"No action\" and escalation outcomes with reason codes (a reject option)",
     "built; previewed (escalation check, ablation A6, O5 metrics)", "RH4"),
    ("N4", "Pre-registered evidence rules, validated with Wilson CIs and used as an independent "
     "check on the model", "built; validated on train; previewed (confidence and rule–model "
     "agreement checks)", "RH5"),
    ("N5", "Break-even explanations per trade and action", "built (unit tests, worked trades)",
     "—"),
    ("N6", "Decision stability when the assumptions change; a robust (minimax-regret) variant",
     "planned", "flip rates"),
    ("N7", "Shift-aware operation: a time-respecting monthly base-rate update", "planned",
     "base-rate experiment"),
    ("N8", "SLM action notes with a mutation-tested faithfulness checker", "planned (agent layer)",
     "O4"),
    ("N9", "Evaluation in money and analyst hours with a day-by-day simulator", "built; "
     "previewed (engine vs baselines on s2_tune); the misspecified mode is planned", "RH1, RH6"),
)  # fmt: skip


# --------------------------------------------------------------------------------------
# paths and small helpers
# --------------------------------------------------------------------------------------
def stage1_reports(cfg: Config) -> Path:
    """The frozen full-mode Stage 1 reports (the same in dev and full mode)."""
    return (cfg.root / "reports").resolve()


def rel(cfg: Config, path: Path) -> str:
    """``path`` relative to the folder of the report, with forward slashes."""
    return os.path.relpath(Path(path).resolve(), cfg.reports_dir.resolve()).replace(os.sep, "/")


def repo_rel(cfg: Config, path: Path) -> str:
    """``path`` relative to the repository root (for the source comments)."""
    return os.path.relpath(Path(path).resolve(), cfg.root.resolve()).replace(os.sep, "/")


def source(cfg: Config, *paths: Path, note: str = "") -> str:
    names = ", ".join(repo_rel(cfg, p) for p in paths)
    return f"<!-- source: {names}{f' ({note})' if note else ''} -->"


def figure(cfg: Config, path: Path, caption: str) -> list[str]:
    return [f"![{caption}]({rel(cfg, path)})", "", f"*Figure: {caption}.*", ""]


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def signed(x: float, digits: int = 4) -> str:
    return f"{x:+.{digits}f}".replace("-", "−")


# --------------------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------------------
def load_inputs(cfg: Config) -> dict:
    """Every artifact the report reads, keyed by a short name."""
    from settlefail.stage2 import io as s2io
    from settlefail.stage2.engine import engine_dir
    from settlefail.stage2.experiments import prelim_dir
    from settlefail.stage2.multiclass_xgb import load_summary
    from settlefail.stage2.rules import kept_path

    s1 = stage1_reports(cfg) / "tables"
    s2 = cfg.tables_dir
    p1 = {
        n: s1 / f"{n}.csv"
        for n in (
            "split_summary",
            "final_test_sample_metrics",
            "final_test_full_metrics",
            "final_test_sample_comparisons",
            "final_test_reason_metrics",
            "study_learning_curve_comparisons",
            "calibration_selection",
            "routing_table",
            "explain_global_importance",
            "baselines_xgb_trials",
            "reason_xgb_trials",
        )
    }
    p2 = {
        n: s2 / f"{n}.csv"
        for n in (
            "stage2_input_check",
            "stage2_rules_train",
            "stage2_rules_coverage_train",
            "stage2_engine_summary_s2_tune",
            "stage2_sim_summary_s2_tune",
            "stage2_prelim_diffs",
            "stage2_classification_s2_tune",
            "stage2_prelim_calibration",
            "stage2_prelim_ablation",
            "stage2_prelim_confidence",
            "stage2_prelim_rule_support",
            "stage2_prelim_escalation",
            "stage2_prelim_exact_greedy",
            "stage2_prelim_tier1",
            "stage2_multiclass_xgb_trials",
        )
    }
    paths = {**p1, **p2}
    missing = [str(p) for p in paths.values() if not p.exists()]
    extra = {
        "results": prelim_dir(cfg) / "results.json",
        "kept": kept_path(cfg),
        "decisions": engine_dir(cfg) / "decisions_s2_tune.parquet",
        "schema": s2io.contract_dir(cfg) / "schema.json",
        "routing": cfg.root / "outputs" / "models" / "routing.json",
        "dataset_readme": cfg.root / "data" / "raw" / "README.md",
        "prereg": cfg.root / "docs" / "stage2_preregistration.md",
    }
    missing += [str(p) for p in extra.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "midterm-report needs these artifacts (run the earlier commands first): "
            + "; ".join(missing)
        )
    t = {n: pd.read_csv(p) for n, p in paths.items()}
    return {
        "t": t,
        "paths": {**paths, **extra},
        "f": read_json(extra["results"]),
        "kept": read_json(extra["kept"]),
        "schema": read_json(extra["schema"]),
        "routing": read_json(extra["routing"]),
        "mc": load_summary(cfg),
        "confidence_counts": pd.read_parquet(extra["decisions"], columns=["confidence"])[
            "confidence"
        ]
        .value_counts()
        .to_dict(),
        "flagged_threshold": s2io.flagged_threshold(cfg)["threshold"],
    }


# --------------------------------------------------------------------------------------
# facts used in several places
# --------------------------------------------------------------------------------------
def _metric(df: pd.DataFrame, model: str, metric: str) -> pd.Series:
    r = df[(df["model"] == model) & (df["metric"] == metric)]
    if r.empty:
        raise KeyError(f"no {model} / {metric} row")
    return r.iloc[0]


def _pair(cmp: pd.DataFrame, a: str, b: str, metric: str) -> pd.Series:
    r = cmp[(cmp["model_a"] == a) & (cmp["model_b"] == b) & (cmp["metric"] == metric)]
    if r.empty:
        raise KeyError(f"no {a} vs {b} / {metric} comparison")
    return r.iloc[0]


def _learning_curve(t: dict) -> pd.DataFrame:
    lc = t["study_learning_curve_comparisons"]
    return lc[(lc["family"] == "tabpfn vs xgb") & (lc["metric"] == "pr_auc")].sort_values("size")


def _diff(t: dict, other: str, metric: str, budget: float, mode: str = "hours") -> pd.Series:
    d = t["stage2_prelim_diffs"]
    return d[(d["other"] == other) & (d["metric"] == metric) & (d["budget"] == budget)
             & (d["mode"] == mode)].iloc[0]  # fmt: skip


def _summ(t: dict, method: str, budget: float, mode: str = "hours") -> pd.Series:
    s = t["stage2_sim_summary_s2_tune"]
    return s[(s["method"] == method) & (s["budget"] == budget) & (s["mode"] == mode)].iloc[0]


def abstract_facts(inp: dict) -> dict:
    t, f = inp["t"], inp["f"]
    split = t["split_summary"].set_index("split")
    full = t["final_test_full_metrics"]
    cmp = t["final_test_sample_comparisons"]
    lc = _learning_curve(t)
    small, large = lc.iloc[0], lc.iloc[-1]
    tp = _pair(cmp, "tabpfn", "xgb", "pr_auc")
    rf1 = _metric(t["final_test_reason_metrics"], "xgb", "macro_f1")
    pb = f["primary_budget"]
    eng, ro = _summ(t, "engine", pb), _summ(t, "risk_only", pb)
    d = _diff(t, "risk_only", "penalty_avoided", pb)
    rules = t["stage2_rules_train"]
    el_pa = _diff(t, "expected_loss", "penalty_avoided", pb)
    el_ns = _diff(t, "expected_loss", "net_saving", pb)
    return {
        "total_rows": int(split["rows"].sum()),
        "test_rows": int(split.loc["test", "rows"]),
        "xgb_pr_auc": float(_metric(full, "xgb", "pr_auc")["estimate"]),
        "no_skill_pr_auc": float(_metric(full, "no_skill", "pr_auc")["estimate"]),
        "tabpfn_diff": float(tp["diff"]),
        "tabpfn_lo": float(tp["lo"]),
        "tabpfn_hi": float(tp["hi"]),
        "tabpfn_p_holm": float(tp["p_holm"]),
        "lc_small_size": int(small["size"]),
        "lc_small_diff": float(small["diff"]),
        "lc_large_size": int(large["size"]),
        "lc_large_diff": float(large["diff"]),
        "reason_macro_f1": float(rf1["estimate"]),
        "rules_kept": int(rules["kept"].sum()),
        "rules_total": len(rules),
        "days": int(f["days"]),
        "budget": float(pb),
        "engine_pa": float(eng["daily_penalty_avoided"]),
        "risk_only_pa": float(ro["daily_penalty_avoided"]),
        "diff": float(d["mean_daily_diff"]),
        "diff_lo": float(d["diff_lo"]),
        "diff_hi": float(d["diff_hi"]),
        "days_better": int(d["ref_better_days"]),
        "engine_fp": float(eng["daily_fails_prevented"]),
        "risk_only_fp": float(ro["daily_fails_prevented"]),
        "el_pa_diff": float(el_pa["mean_daily_diff"]),
        "el_pa_lo": float(el_pa["diff_lo"]),
        "el_pa_hi": float(el_pa["diff_hi"]),
        "el_ns_diff": float(el_ns["mean_daily_diff"]),
        "el_ns_lo": float(el_ns["diff_lo"]),
        "el_ns_hi": float(el_ns["diff_hi"]),
    }


def _dir(lo: float, hi: float, more: str, less: str, same: str) -> str:
    return more if lo > 0 else less if hi < 0 else same


def abstract_text(a: dict) -> str:
    """At most 250 words; every number comes from ``a`` (``abstract_facts``); the direction
    words follow the CIs."""
    fewer = a["engine_fp"] < a["risk_only_fp"]
    el_same = a["el_pa_lo"] <= 0 <= a["el_pa_hi"]
    text = (
        "Settlement fails incur cash penalties under the EU Central Securities Depositories "
        "Regulation, and operations teams have limited hours to prevent them. On a public "
        f"synthetic dataset of {a['total_rows']:,} trades, Stage 1 predicts the probability that "
        f"a trade fails and its likely reason. On all {a['test_rows']:,} test trades XGBoost "
        f"reached a PR-AUC of {a['xgb_pr_auc']:.3f} (no-skill {a['no_skill_pr_auc']:.3f}); the "
        f"pretrained TabPFN added {signed(a['tabpfn_diff'])} on a 100,000-trade sample "
        f"(Holm-adjusted p = {a['tabpfn_p_holm']:.3g}), and {signed(a['lc_small_diff'])} with "
        f"{a['lc_small_size']:,} training rows. The reason model reached a macro-F1 of "
        f"{a['reason_macro_f1']:.3f}. Stage 2, the subject of this report, turns these "
        "predictions into one of five corrective actions per trade and a daily review queue. It "
        f"combines pre-registered evidence rules ({a['rules_kept']} of {a['rules_total']} kept "
        "after Wilson-interval validation), a confidence scorer, a cost model, a decision table "
        "with explicit \"No action\" and escalation outcomes, and ranking by net benefit per "
        f"analyst hour. On one development month ({a['days']} settlement days, default "
        f"parameters) at the {a['budget']:.0%} budget, the engine avoided "
        f"{_dir(a['diff_lo'], a['diff_hi'], 'more', 'less', 'about the same')} penalty per day "
        f"than risk-only ranking ({eur_ci(a['diff'], a['diff_lo'], a['diff_hi'], signed=True)}, "
        f"better on {a['days_better']} of {a['days']} days) but prevented "
        f"{'fewer' if fewer else 'more'} fails ({a['engine_fp']:.2f} vs {a['risk_only_fp']:.2f})"
        + (", because it prioritises large-notional trades." if fewer else ".")
    )
    if el_same and a["el_ns_lo"] > 0:
        text += (
            " An expected-loss ranking avoided a similar penalty, but the engine saved more net "
            f"of action costs ({eur_ci(a['el_ns_diff'], a['el_ns_lo'], a['el_ns_hi'], signed=True)}"
            "), so the gain mainly reflects cost awareness."
        )
    return text + (
        " All money figures are simulated expected values; the results are preliminary, and "
        "the pre-registered hypotheses are tested once on the test months."
    )


# --------------------------------------------------------------------------------------
# sections
# --------------------------------------------------------------------------------------
def front_matter(cfg: Config, inp: dict) -> list[str]:
    src = Path(cfg.source).name if cfg.source else "?"
    mode = (
        "full"
        if cfg.mode == "full"
        else f"**dev** (Stage 2 results on the first {cfg['stage2']['dev']['days_per_period']} "
        "settlement days only; for debugging, not for submission)"
    )
    a = abstract_facts(inp)
    text = abstract_text(a)
    n = word_count(text)
    if n > ABSTRACT_MAX_WORDS:
        raise ValueError(f"The abstract has {n} words (at most {ABSTRACT_MAX_WORDS}).")
    return [
        f"# {TITLE}",
        "",
        "## Mid-term report (draft)",
        "",
        "| | |",
        "|---|---|",
        "| Student | [STUDENT: name] |",
        "| Student ID | [STUDENT: ID] |",
        "| Supervisor | [STUDENT: supervisor] |",
        "| Date | [STUDENT: date] |",
        "",
        f"> **{BANNER}**",
        "",
        f"> Generated by `python -m settlefail.cli midterm-report --config {src}` (mode: {mode}) "
        "from saved artifacts: the frozen Stage 1 tables and figures in `reports/`, and the "
        "Stage 2 outputs. Every table has an HTML comment naming its source file. Regenerate "
        "with the same command; do not edit the numbers by hand.",
        "",
        "## Abstract",
        "",
        f"<!-- {n} words; sources: reports/tables/split_summary.csv, final_test_full_metrics.csv, "
        "final_test_sample_comparisons.csv, study_learning_curve_comparisons.csv, "
        "final_test_reason_metrics.csv, stage2_rules_train.csv, stage2_sim_summary_s2_tune.csv, "
        "stage2_prelim_diffs.csv -->",
        text,
        "",
    ]


def section_intro(cfg: Config, inp: dict) -> list[str]:
    s = cfg["stage2"]
    rates = s["penalty_rate_bp_per_day"]
    reg = [c for c, v in rates.items() if "2017/389" in str(v["source"])]
    rate_txt = ", ".join(f"{c.replace('_', ' ')} {rates[c]['value']:g} bp" for c in reg)
    objectives = pd.DataFrame(
        [
            {"objective": "O1. Predicting settlement fails: P(fail) and P(reason | fail), with "
             "per-trade explanations", "stage": "1", "status": "done (test evaluated once)"},
            {"objective": "O2. When is the pretrained model worth it? (TabPFN vs tuned XGBoost)",
             "stage": "1", "status": "done (study in a reduced form, D-035 and D-036)"},
            {"objective": "O3. Action engine (headline): action macro-F1 and per-action recall; "
             "fails prevented and penalty avoided at 1%, 2% and 5% budgets vs baselines",
             "stage": "2", "status": "preliminary (s2_tune)"},
            {"objective": "O4. Agent and SLM notes: faithfulness, latency and cost",
             "stage": "2", "status": "planned (agent layer)"},
            {"objective": "O5. Operational efficiency: hours per prevented fail, share of flagged "
             "trades safely closed as \"No action\", escalation rate", "stage": "2",
             "status": "preliminary (s2_tune)"},
        ]
    )  # fmt: skip
    return [
        "## 1. Introduction",
        "",
        "A settlement fail happens when a trade does not settle on its intended settlement date. "
        "Under the EU Central Securities Depositories Regulation (CSDR), the failing party pays "
        "a daily cash penalty; Commission Delegated Regulation (EU) 2017/389 sets the rates, for "
        f"example {rate_txt} of the notional per business day (`configs/stage2.yaml`).",
        "",
        "A risk score alone does not prevent a fail. Someone still has to choose what to do "
        "(fix the settlement instructions, arrange a borrow, chase a confirmation, escalate, or "
        "do nothing) and in which order, within the analyst hours of the day. A trade with a "
        "high P(fail) may be cheap to ignore, and a likely cause may have no effective action. "
        "This project therefore has two stages: Stage 1 predicts which trades may fail and why; "
        "Stage 2 turns that into actions within limited analyst hours.",
        "",
        "O1 and O2 are worded as in `reports/stage1_summary.md` and the Stage 1 spec; O3–O5 "
        "come from the proposal (Stage 2 spec, section 0).",
        "",
        df_to_markdown(objectives),
    ]


def section_data(cfg: Config, inp: dict) -> list[str]:
    t, paths = inp["t"], inp["paths"]
    split = t["split_summary"]
    readme = Path(paths["dataset_readme"]).read_text(encoding="utf-8")
    lic = re.search(r"^license:\s*(\S+)", readme, flags=re.M)
    licence = lic.group(1).upper() if lic else "[STUDENT: check]"
    feats = cfg["features"]
    n_feat = sum(len(feats[k]) for k in ("categorical", "binary", "numeric"))
    reasons = cfg["targets"]["reason_classes"]
    tab = pd.DataFrame(
        {
            "split": split["split"],
            "trade months": split["months"],
            "trade dates": split["trade_date_min"] + " to " + split["trade_date_max"],
            "trades": split["rows"].map(thousands),
            "fails": split["fails"].map(thousands),
            "fail rate": split["fail_rate"].map(lambda x: pct(x, 2)),
            **{f"share {r}": split[f"share_{r}"].map(pct) for r in reasons},
        }
    )
    chk = t["stage2_input_check"]
    shift = chk[chk["check"].str.contains("D-039")]
    shift_tab = pd.DataFrame(
        {
            "quantity": shift["check"].str.replace(" (D-039)", "", regex=False),
            "period": shift["split"],
            "value": [pct(float(v), 2) if "fail rate" in c else f"{float(v):.3f}"
                      for c, v in zip(shift["check"], shift["value"], strict=True)],
        }
    )  # fmt: skip
    f = inp["f"]
    return [
        "## 2. Data",
        "",
        f"- **Source:** the public Hugging Face dataset `{cfg['data']['hf_repo']}`, revision "
        f"`{str(cfg['data']['hf_revision'])[:12]}`, licence {licence} (dataset README). It is "
        "fully synthetic, made by a seeded generator. The generator's code and its `truth/` "
        "folder were never read.",
        f"- **Size:** {int(split['rows'].sum()):,} trades over "
        f"{cfg['data']['expected']['business_days']} business days (24 trade months).",
        f"- **Features:** the {n_feat} model features ({len(feats['categorical'])} categorical, "
        f"{len(feats['binary'])} binary, {len(feats['numeric'])} numeric). Identifiers, dates, "
        "notional and labels are never model inputs; Stage 2 uses the notional only in the cost "
        "model.",
        "- **Labels** (evaluation only): `failed`; `fail_reason` (ssi_problem, shortfall, "
        "unmatched, other); `scenario_mask` (reporting only).",
        "- **Split** by trade month, with 5-business-day gaps between the parts (the `gap` row). "
        "Validation is split into val_tune (tuning, early stopping) and val_cal (calibration, "
        "routing, thresholds). Stage 2 splits val_cal again: **s2_tune** = trade month 19 "
        f"({thousands(f['trades'])} trades over {f['days']} settlement days in this mode), the only "
        "period used in this report, and "
        "**s2_holdout** = month 20, kept for one honest validation in the final.",
        "",
        source(cfg, paths["split_summary"]),
        df_to_markdown(tab),
        "**A known shift.** The fail rate is about twice as high on test as on val_cal, while "
        "the ranking quality (ROC-AUC) barely changes (Stage 1 decision D-039):",
        "",
        source(cfg, paths["stage2_input_check"], note="read from the Stage 1 tables"),
        df_to_markdown(shift_tab),
        "Stage 2's money estimates use P(fail) directly, so this shift matters for the final "
        "(section 6).",
        "",
    ]


def section_stage1(cfg: Config, inp: dict) -> list[str]:
    t, paths, routing = inp["t"], inp["paths"], inp["routing"]
    s1f = stage1_reports(cfg) / "figures"
    cal = t["calibration_selection"]
    cal_sel = cal[cal["selected"].astype(bool)]
    cal_txt = ", ".join(f"{MODEL_NAMES.get(m, m)} {meth.replace('platt', 'Platt')}" for m, meth in
                        zip(cal_sel["model"], cal_sel["method"], strict=True))  # fmt: skip
    routes = t["routing_table"]["route"].value_counts()
    imp = t["explain_global_importance"].head(5)
    thr = routing.get("thresholds", {})
    lines = [
        "## 3. Stage 1: failure and reason prediction",
        "",
        "### 3.1 Methods",
        "",
        "- **Leakage controls.** Model inputs come only from the 20 features (one function, "
        "`get_model_inputs()`); identifiers, dates, notional and labels are refused. Every "
        "imputer, encoder, model and TabPFN context is fitted on the train months only. The "
        "provided rolling fail-rate features were checked for look-ahead (`01_data_audit.md`).",
        f"- **Models.** Logistic regression (C chosen on val_tune); XGBoost tuned with Optuna "
        f"({len(t['baselines_xgb_trials'])} trials, early stopping on val_tune); TabPFN through "
        f"the Prior Labs API (model `{cfg['tabpfn']['model_path']}`), with the whole train set as "
        "the main context and smaller selected contexts as alternatives.",
        f"- **Calibration** on val_cal (out-of-fold), Platt or isotonic chosen by Brier: "
        f"{cal_txt} (`05_calibration.md`).",
        "- **Routing.** Each asset class × counterparty-type segment, plus a cold-start segment, "
        f"is sent to XGBoost or TabPFN by a rule fitted on val_cal (N = {routing['N']}; "
        f"{int(routes.get('tabpfn', 0))} of {int(routes.sum())} segments to TabPFN). The routed, "
        "calibrated score is `p_fail_final`, the Stage 2 input.",
        f"- **Reason model.** XGBoost `multi:softprob` with balanced weights, tuned on the "
        f"failed val_tune trades by log loss ({len(t['reason_xgb_trials'])} trials), against "
        "multinomial logistic regression and the class prior (`04_reason_model.md`).",
        "- **Explanations.** TreeSHAP on XGBoost: the top three features per trade. The five "
        "features with the largest mean |SHAP| on val_cal: "
        + ", ".join(f"`{x}` ({v:.3f})" for x, v in zip(imp["feature"], imp["mean_abs_shap"],
                                                       strict=True))  # fmt: skip
        + ".",
        "- **Thresholds** chosen on val_cal and applied unchanged to test: F1-max "
        f"{thr.get('f1_max', float('nan')):.4f}, Youden {thr.get('youden', float('nan')):.4f}, "
        f"precision ≥ 0.5 {thr.get('precision_50', float('nan')):.4f} (for `p_fail_final`).",
        "- **Statistics.** 95% CIs from a day-blocked, month-stratified bootstrap; paired "
        "bootstrap and DeLong tests, Holm-adjusted within each family.",
        "",
    ]
    # 3.2 results on test
    sm, fm = t["final_test_sample_metrics"], t["final_test_full_metrics"]
    prev = float(_metric(sm, "no_skill", "pr_auc")["estimate"])

    def row(df, model, raw, cal, prevalence):
        def ci(m, metric, digits=4):
            r = _metric(df, m, metric)
            return num_ci(r["estimate"], r["lo"], r["hi"], digits)

        top1p = _metric(df, raw, "top1_precision")
        return {
            "model": MODEL_NAMES[model],
            "PR-AUC": ci(raw, "pr_auc"),
            "ROC-AUC": ci(raw, "roc_auc"),
            "Brier (calibrated)": ci(cal, "brier"),
            "ECE (calibrated, equal mass)": ci(cal, "ece_mass"),
            "top-1% capture": ci(raw, "top1_capture"),
            "top-1% precision": ci(raw, "top1_precision"),
            "lift at top 1%": f"{top1p['estimate'] / prevalence:.1f}",
        }

    sample_rows = []
    for m in ("lr", "xgb", "tabpfn", "tabpfn_best", "routed", "no_skill"):
        raw = m
        cal = m if m in ("routed", "no_skill") else f"{m}_cal"
        sample_rows.append(row(sm, m, raw, cal, prev))
    prev_f = float(_metric(fm, "no_skill", "pr_auc")["estimate"])
    full_rows = [row(fm, m, m, m if m in ("routed", "no_skill") else f"{m}_cal", prev_f)
                 for m in ("lr", "xgb", "routed", "no_skill")]  # fmt: skip
    cmp = t["final_test_sample_comparisons"]
    pairs = []
    for a, b, metric in KEY_PAIRS:
        r = _pair(cmp, a, b, metric)
        pairs.append(
            {
                "comparison": f"{PAIR_NAMES[a]} − {PAIR_NAMES[b]}",
                "metric": METRIC_NAMES[metric],
                "difference [95% CI]": num_ci(r["diff"], r["lo"], r["hi"], 4),
                "Holm family": r["family"],
                "p (Holm)": f"{r['p_holm']:.3g}",
                "significant": yes(r["reject"]),
            }
        )
    rm = t["final_test_reason_metrics"]
    reason = pd.DataFrame(
        [
            {
                "model": {"prior": "Class prior", "lr": "Logistic regression",
                          "xgb": "XGBoost"}[m],  # fmt: skip
                **{
                    lab: num_ci(*_metric(rm, m, k)[["estimate", "lo", "hi"]], 4)
                    for k, lab in (("accuracy", "accuracy"), ("macro_f1", "macro-F1"),
                                   ("log_loss", "log loss"), ("top_label_ece", "top-label ECE"))
                },  # fmt: skip
            }
            for m in ("prior", "lr", "xgb")
        ]
    )
    split = t["split_summary"].set_index("split")
    lines += [
        "### 3.2 Results on test (one-time evaluation)",
        "",
        "The test months were scored once, after the `stage1-freeze` tag; nothing was tuned or "
        "selected on test. TabPFN was scored on a comparison sample of 100,000 test trades "
        "(the same share of every settlement day, D-033). PR-AUC, ROC-AUC and top-k use the raw "
        "scores; Brier and ECE the calibrated ones. Lift at top 1% = top-1% precision ÷ the fail "
        "rate of the scored trades (the no-skill PR-AUC). The routed score exists only "
        "calibrated, so its row uses the calibrated scores throughout.",
        "",
        "**Comparison sample (100,000 test trades):**",
        "",
        source(cfg, paths["final_test_sample_metrics"]),
        df_to_markdown(pd.DataFrame(sample_rows)),
        f"**All {int(split.loc['test', 'rows']):,} test trades** (models scored locally):",
        "",
        source(cfg, paths["final_test_full_metrics"]),
        df_to_markdown(pd.DataFrame(full_rows)),
        "**Paired comparisons on the comparison sample** (a selection; every row is in "
        "`03_stage1_results.md`, section 7):",
        "",
        source(cfg, paths["final_test_sample_comparisons"]),
        df_to_markdown(pd.DataFrame(pairs)),
        "**Reason model on the failed test trades:**",
        "",
        source(cfg, paths["final_test_reason_metrics"]),
        df_to_markdown(reason),
        *figure(cfg, s1f / "final_test_pr_curves.png",
                "Precision-recall curves on the test comparison sample (Stage 1, "
                "03_stage1_results.md)"),
    ]  # fmt: skip
    # 3.3 learning curve
    lc = _learning_curve(t)
    lct = pd.DataFrame(
        {
            "training rows": lc["size"].map(thousands),
            "TabPFN PR-AUC": lc["a"].map(lambda x: f"{x:.4f}"),
            "XGBoost PR-AUC": lc["b"].map(lambda x: f"{x:.4f}"),
            "difference [95% CI]": [num_ci(d, lo, hi, 4) for d, lo, hi in
                                    zip(lc["diff"], lc["lo"], lc["hi"], strict=True)],
            "p (Holm, D-039, primary)": lc["p_holm"].map(lambda x: f"{x:.3g}"),
            "significant (D-039)": lc["reject"].map(yes),
            "p (Holm, D-038 grouping)": lc["p_holm_d038"].map(lambda x: f"{x:.3g}"),
            "significant (D-038)": lc["reject_d038"].map(yes),
        }
    )  # fmt: skip
    n_sig = int(lc["reject"].astype(bool).sum())
    lines += [
        "### 3.3 The TabPFN vs XGBoost study (O2)",
        "",
        "The learning curve trains both models on growing samples of train (five seeds per "
        "size) and scores the same test comparison sample. The primary analysis is the planned "
        "single Holm family over all 54 learning-curve comparisons, with B = 10,000 (decision "
        "D-039); the D-038 grouping (Holm within each model pair) is shown beside it. "
        f"TabPFN − XGBoost PR-AUC is significant at {n_sig} of {len(lc)} sizes under D-039.",
        "",
        source(cfg, paths["study_learning_curve_comparisons"],
               note="family tabpfn vs xgb, metric pr_auc"),
        df_to_markdown(lct),
        *figure(cfg, s1f / "study_learning_curve.png",
                "Learning curve: PR-AUC, top-1% capture and F1 vs training rows (Stage 1, "
                "06_tabpfn_study.md)"),
        "The other study parts (failure rate, cold start, drift, context size and calibration) "
        "and the draft guideline are in `06_tabpfn_study.md` and `stage1_summary.md`, section 3.",
        "",
    ]  # fmt: skip
    # 3.4 verification
    from settlefail.stage2 import io as s2io

    tags = [(tag, s2io.tag_commit(cfg, tag)) for tag in
            ("stage1-freeze", "stage1-v1.0", "stage1-v1.1", "stage2-prereg")]  # fmt: skip
    chk = t["stage2_input_check"].set_index("check")
    lock_status = chk["status"].get("outputs/TEST_EVALUATED.lock", "?")
    locks = [p.name for p in sorted(cfg.root.glob("requirements*.lock.txt"))]
    n_tests = sum(len(re.findall(r"^\s*def test_", p.read_text(encoding="utf-8"), flags=re.M))
                  for p in (cfg.root / "tests").rglob("test_*.py"))  # fmt: skip
    n_s2 = sum(len(re.findall(r"^\s*def test_", p.read_text(encoding="utf-8"), flags=re.M))
               for p in (cfg.root / "tests" / "stage2").rglob("test_*.py"))  # fmt: skip
    lines += [
        "### 3.4 Verification and reproducibility",
        "",
        "- **Tags:** "
        + "; ".join(f"`{tag}` ({c[:7] if c else 'missing'})" for tag, c in tags)
        + ". Git stays local (no remote).",
        f"- **Test lock:** `outputs/TEST_EVALUATED.lock` ({lock_status} in the Stage 2 input "
        "check): the test labels were read once, by `evaluate --final`.",
        f"- **Pinned environment:** {', '.join(f'`{x}`' for x in locks)} (exact versions).",
        "- **Run manifests** record the git state at the start of every run, with a hash of any "
        "uncommitted change (D-040); Stage 2 full-mode runs refuse uncommitted code.",
        f"- **Tests:** {n_tests} test functions in `tests/` ({n_s2} of them for Stage 2), run "
        "with `pytest`. The Stage 1 verification record (`reports/VERIFICATION.md`) checks every "
        "phase against the Stage 1 spec.",
        "",
    ]
    # 3.5 contract
    sch = inp["schema"]
    files = sch.get("files", {})
    ctab = pd.DataFrame(
        [
            {"file": f"`outputs/stage1/{name}`", "purpose": spec.get("purpose", ""),
             "columns": len(spec.get("columns", [])),
             "key columns": ", ".join(f"`{c['name']}`" for c in spec.get("columns", [])
                                      if re.match(r"(p_fail_final|p_reason_|shap_top1|cold_start|"
                                                  r"notional|failed|fail_reason)", c["name"]))}
            for name, spec in files.items()
        ]
    )  # fmt: skip
    lines += [
        "### 3.5 What Stage 1 hands to Stage 2 (the contract)",
        "",
        f"Contract version {sch.get('contract_version', '?')}, generated "
        f"{sch.get('generated', '?')}, joined on `{sch.get('join_key', 'trade_id')}`; the daily "
        f"grouping column is `{sch.get('daily_group_col', 'settle_date')}`. Every Stage 2 run "
        "checks the SHA-256 checksums of these files (`outputs/stage2/stage1_inputs.json`), and "
        "Stage 2 never retrains or rescores Stage 1.",
        "",
        source(cfg, inp["paths"]["schema"]),
        df_to_markdown(ctab),
        "The label file is read only by the Stage 2 evaluation code (a test scans the decision "
        "modules for label names), and only for s2_tune in this scope.",
        "",
    ]
    return lines


def section_stage2(cfg: Config, inp: dict) -> list[str]:
    t, f, paths = inp["t"], inp["f"], inp["paths"]
    s = cfg["stage2"]
    figs = cfg.figures_dir
    lines = [
        "## 4. Stage 2: the action engine",
        "",
        "### 4.1 Design overview",
        "",
        "For each trade, at the prediction cut-off before its intended settlement date, the "
        "engine recommends one of five actions (fix_ssi, arrange_borrow, chase_confirmation, "
        "escalate, no_action) and a place in the day's review queue. Components 1–5 are plain, "
        "deterministic Python with no language model; they never read a label (a test scans "
        "them). The agent layer (component 6) comes later.",
        "",
        *figure(cfg, figs / "stage2_engine_flowchart.png", "The engine: components 1–5"),
        ENGINE_MERMAID,
        "",
    ]
    # 4.2 rules
    rules = t["stage2_rules_train"]
    kept = rules[rules["kept"].astype(bool)]
    dropped = rules[~rules["kept"].astype(bool)]
    kc = inp["kept"]["keep_criteria"]
    ktab = pd.DataFrame(
        {
            "rule": kept["id"],
            "cause": kept["cause"],
            "condition": kept["condition"],
            "fails fired": kept["fails_fired"].map(thousands),
            "precision [Wilson 95% CI]": [pct_ci(a, b, c) for a, b, c in zip(
                kept["precision"], kept["precision_lo"], kept["precision_hi"], strict=True)],
            "base share": kept["base_share"].map(pct),
            "lift (lower bound)": kept["lift_lower"].map(dec),
            "coverage of its cause": kept["coverage"].map(pct),
        }
    )  # fmt: skip
    cov = t["stage2_rules_coverage_train"]
    covt = pd.DataFrame(
        {
            "cause": cov["cause"],
            "kept rules": cov["kept_rules"].fillna("—"),
            "fails": cov["cause_fails"].map(thousands),
            "covered [95% CI]": [pct_ci(a, b, c) for a, b, c in
                                 zip(cov["coverage"], cov["coverage_lo"], cov["coverage_hi"],
                                     strict=True)],
        }
    )  # fmt: skip
    drop_txt = "; ".join(f"`{r['id']}` ({_failed_criteria(r)})" for _, r in dropped.iterrows())
    lines += [
        "### 4.2 Evidence rules and their validation",
        "",
        f"{len(rules)} rules, written from domain knowledge (never from the generator) and "
        "pre-registered before any label was read (tag `stage2-prereg`), map trade attributes "
        "to a failure cause. Each one is validated on the train months: precision = the share of "
        "the failed trades it fires on whose true reason is its cause, with a Wilson 95% CI. A "
        f"rule is kept if it fires on at least {kc['min_fired_fails']} failed trades, its "
        f"precision's lower bound is at least {kc['min_precision_lower']:g}, and that lower "
        f"bound is at least {kc['min_lift_lower']:g} × the cause's base share. "
        f"**{len(kept)} of {len(rules)} are kept.**",
        "",
        source(cfg, paths["stage2_rules_train"]),
        df_to_markdown(ktab) if len(kept) else "No rule is kept in this mode.\n",
        f"Dropped: {drop_txt or 'none'}. The full table is in Appendix A and "
        f"`{repo_rel(cfg, cfg.reports_dir / '07_evidence_rules.md')}`.",
        "",
        source(cfg, paths["stage2_rules_coverage_train"]),
        df_to_markdown(covt),
        *figure(cfg, figs / "stage2_rules_precision.png",
                "Precision of each rule on train with Wilson 95% CIs, and the cause's base share"),
    ]  # fmt: skip
    # 4.3 confidence
    cc = inp["confidence_counts"]
    total = sum(cc.values()) or 1
    lines += [
        "### 4.3 The confidence scorer",
        "",
        "For each trade, three pieces of evidence about the most likely reason r1 give points: "
        "whether the kept rules that fire agree with r1 (rule support), whether the trade's "
        "positive SHAP contributions point to r1's features (SHAP support, through a "
        "feature-to-cause map), and the margin between the two largest reason probabilities.",
        "",
        source(cfg, cfg.root / "configs" / "stage2.yaml", note="stage2.confidence"),
        df_to_markdown(confidence_frame(cfg)),
        "On s2_tune: "
        + ", ".join(f"{lvl} {thousands(cc.get(lvl, 0))} ({pct(cc.get(lvl, 0) / total)})"
                    for lvl in ("high", "medium", "low"))  # fmt: skip
        + f" of {thousands(total)} trades. "
        + source(cfg, paths["decisions"]),
        "",
    ]
    # 4.4 cost model
    ap = s["action_params"]
    eff = s["effectiveness"]
    act_tab = pd.DataFrame(
        [
            {
                "action": a,
                "analyst hours": f"{ap[a]['hours']:g}",
                "cost (EUR)": f"{ap[a]['cost_eur']:g}",
                "cost (bp of notional)": f"{ap[a]['cost_bp_notional']:g}",
                "effectiveness by reason": ", ".join(f"{r} {v:g}" for r, v in eff[a].items()
                                                     if v > 0),  # fmt: skip
            }
            for a in s["actions"]
            if a != "no_action"
        ]
    )
    rate_tab = pd.DataFrame(
        [{"asset class": c, "penalty rate (bp per day)": f"{v['value']:g}", "source": v["source"]}
         for c, v in s["penalty_rate_bp_per_day"].items()]
    )  # fmt: skip
    dl = ", ".join(f"{r} {v['value']:g}" for r, v in s["days_late_by_reason"].items())
    lines += [
        "### 4.4 The cost model",
        "",
        "For a trade with notional N, asset-class penalty rate (bp per business day), P(fail) = "
        "P and reason mix q_r = P(reason r | fail):",
        "",
        "- loss if it fails for reason r: L_r = N × rate × 10⁻⁴ × D_r + F (D_r: business days "
        f"late; F: fixed cost per fail, {s['money']['fail_fixed_cost_eur']['value']:g} EUR here)",
        "- expected penalty: EP = P × Σ_r q_r L_r",
        "- expected penalty avoided by action a: EPA_a = P × Σ_r q_r E[a, r] L_r (E: "
        "effectiveness)",
        "- action cost: K_a = cost_EUR + N × cost_bp × 10⁻⁴; net benefit NB_a = EPA_a − K_a; "
        "value per analyst hour V_a = NB_a / hours_a",
        "",
        f"Days late per reason (assumption): {dl}. Penalty rates:",
        "",
        source(cfg, cfg.root / "configs" / "stage2.yaml",
               note="generated into docs/stage2_assumptions.md"),
        df_to_markdown(rate_tab),
        "Actions (every value is an assumption for the student to confirm):",
        "",
        df_to_markdown(act_tab),
        f"> {SIMULATION_CAVEAT}",
        "",
        "The full assumptions table, with sources and the ±50% ranges of the final's "
        "sensitivity analysis, is Appendix C.",
        "",
    ]  # fmt: skip
    # 4.5 decision table
    es = t["stage2_engine_summary_s2_tune"]
    counts = es.groupby("reason_code")["trades"].sum()
    dt = decision_table_frame(cfg, float(f["high_value_limit"]))
    dt["s2_tune trades"] = dt["reason code"].map(lambda c: thousands(counts.get(c, 0)))
    from settlefail.stage2.docs import DECISION_MERMAID

    e = s["escalation"]
    lines += [
        "### 4.5 The decision table",
        "",
        "NB is computed for the four acting actions; then the rules are applied in order and "
        "the first match wins. Every decision stores its reason code. A low-confidence trade "
        "that reaches rule 6 is marked `needs_review` "
        f"({thousands(f['needs_review'])} trades on s2_tune).",
        "",
        source(cfg, paths["stage2_engine_summary_s2_tune"], note="trade counts; the table is "
               "docs/stage2_decision_table.md"),
        df_to_markdown(dt),
        *figure(cfg, figs / "stage2_decision_flowchart.png", "The decision table as a flowchart"),
        DECISION_MERMAID.replace("{hv_p}", f"{e['high_value_min_p_fail']:g}").replace(
            "{un_p}", f"{e['unexplained_min_p_fail']:g}"),
        "",
    ]  # fmt: skip
    # 4.6 capacity
    cap = s["capacity"]
    ex = f["exact_vs_greedy"]
    t1 = t["stage2_prelim_tier1"]
    t1p = t1[t1["budget"] == f["primary_budget"]]
    lines += [
        "### 4.6 The capacity prioritiser",
        "",
        f"- **Hours budget per day:** H_day = budget × n_day × "
        f"{cap['reference_hours_per_review']:g} h, for budgets "
        f"{', '.join(f'{b:.0%}' for b in cap['budgets'])} of the day's trades (primary "
        f"{cap['primary_budget']:.0%}).",
        "- **Tiers:** tier 1 (high-value escalations, rule 1) is queued first, by EP; then every "
        "other acting decision by V. **Greedy fill:** take each trade that fits in the hours "
        "left, skip the rest and keep going. no_action trades are never queued.",
        "- **Count check:** every review counts as one trade, k = ⌈budget × n_day⌉.",
        f"- **Exact check:** per day and budget, `scipy.optimize.milp` solves the same tier-2 "
        f"knapsack exactly. On s2_tune, greedy ÷ optimal NB is at least {ex['min_ratio']:.5f} "
        f"(median {ex['median_ratio']:.5f}); Proposition 3 (greedy ≥ optimum − the largest NB) "
        f"holds on {'every one' if ex['prop3_all_ok'] else 'NOT every one'} of the "
        f"{ex['cells']} day-budget cells; the solver needs at most {ex['max_exact_s']:.3f} s.",
        f"- **Tier-1 load** at {f['primary_budget']:.0%}: between "
        f"{pct(t1p['tier1_share_of_capacity'].min())} and "
        f"{pct(t1p['tier1_share_of_capacity'].max())} of the day's hours (median "
        f"{pct(t1p['tier1_share_of_capacity'].median())}). "
        + source(cfg, paths["stage2_prelim_tier1"], paths["results"]),
        "",
        "### 4.7 Break-even explanations",
        "",
        "For each trade and action the engine stores the notional and the P(fail) at which the "
        "action starts to pay (NB = 0), with everything else fixed:",
        "",
        "- NB_a is linear in N: NB_a(N) = N × [P × Σ_r q_r E[a, r] × rate × 10⁻⁴ × D_r − cost_bp × "
        "10⁻⁴] + [P × Σ_r q_r E[a, r] × F − cost_EUR], so the break-even notional is the root of "
        "that line (never, if the slope is not positive);",
        "- NB_a is linear in P: the break-even P(fail) is K_a / (Σ_r q_r E[a, r] L_r) (above 1 "
        "means the action never pays for this trade).",
        "",
        "This gives explanations such as \"No action: fixing the SSI pays only above a notional "
        "of EUR X\". Unit tests check both values against NB = 0; section 5.6 shows them for one "
        "trade per action.",
        "",
    ]
    # 4.8 contributions, hypotheses, propositions
    ct = pd.DataFrame(CONTRIBUTIONS, columns=["#", "contribution", "status (mid-term)",
                                             "final test"])  # fmt: skip
    hyp = pd.DataFrame([{"hypothesis": h, "statement": txt, "status": "pre-registered; "
                         "previewed on s2_tune (section 5); tested once on test in the final"}
                        for h, txt in HYPOTHESES])  # fmt: skip
    props = pd.DataFrame(
        [
            {"proposition": "1 (Bayes decision)", "claim": "With calibrated P(fail) and q, and "
             "the cost model true, the highest-NB action (no_action at 0) maximises each trade's "
             "expected net saving", "status": "proof drafted (`docs/stage2_theory.md`); "
             "calibration check in section 5.5"},
            {"proposition": "2 (the naive rule is a special case)", "claim": "Under equal costs, "
             "equal effectiveness, own-reason actions, equal losses and no escalation, the "
             "expected-value rule picks the most likely reason's action", "status": "proof "
             "drafted; agree and disagree unit tests pass"},
            {"proposition": "3 (greedy bound)", "claim": "Greedy by NB per hour ≥ optimum − the "
             "largest NB on the tier-2 knapsack", "status": "holds on every s2_tune day-budget "
             "cell" if ex["prop3_all_ok"] else "FAILS on some s2_tune cell"},
        ]
    )  # fmt: skip
    lines += [
        "### 4.8 Research contributions, hypotheses and propositions",
        "",
        "The novelty is in how the parts are formulated, combined and evaluated, not in any "
        "single technique; each contribution has a test that removes or varies it.",
        "",
        df_to_markdown(ct),
        "**Pre-registered hypotheses** (tag `stage2-prereg`; called RH to avoid confusion with "
        "the dataset's hard cases H1–H4):",
        "",
        df_to_markdown(hyp),
        "**Propositions** (`docs/stage2_theory.md`, a draft the student checks and rewrites):",
        "",
        df_to_markdown(props),
    ]
    return lines


def section_results(cfg: Config, inp: dict) -> list[str]:
    t, f, paths, mc = inp["t"], inp["f"], inp["paths"], inp["mc"]
    pb = f["primary_budget"]
    budgets = f["budgets"]
    figs = cfg.figures_dir
    summ, diffs = t["stage2_sim_summary_s2_tune"], t["stage2_prelim_diffs"]
    lines = [
        "## 5. Preliminary results",
        "",
        f"> **{PRELIMINARY}.** One development month (s2_tune = val_cal trade month 19), the "
        "pre-registered default parameters, nothing tuned. Effect sizes come with day-bootstrap "
        "95% CIs; every p-value is indicative, and no hypothesis gets a verdict here.",
        "",
        f"> {SIMULATION_CAVEAT}",
        "",
        "### 5.1 Setup",
        "",
        f"s2_tune has {thousands(f['trades'])} trades over {f['days']} settlement days "
        f"({f['first_day']} to {f['last_day']}), {thousands(f['fails'])} of which fail "
        f"({pct(f['fail_rate'], 2)}). Every method gets the same daily hours budget and the "
        "same greedy fill; the simulator (the only Stage 2 code besides the checks that reads "
        "labels) counts a prevented fail with the action's effectiveness on the true reason. "
        "Baselines: **risk-only** (rank by P(fail), the most likely reason's action), **static "
        "rules** (fixed rule priority, no P(fail), no notional), **multi-class XGBoost** (five "
        "classes trained on train, tuned on val_tune), **expected-loss** (rank by EP), "
        "**random** (a floor) and an **oracle** that knows the labels (a ceiling). Details: "
        f"`{repo_rel(cfg, cfg.reports_dir / 'stage2_preliminary.md')}`.",
        "",
        f"### 5.2 Main comparison at the {pb:.0%} budget",
        "",
        source(cfg, paths["stage2_sim_summary_s2_tune"]),
        df_to_markdown(summary_table(summ, pb)),
        source(cfg, paths["stage2_prelim_diffs"]),
        df_to_markdown(diff_table(diffs, pb)),
        *figure(cfg, figs / f"stage2_daily_pa_box_{pb * 100:g}pct.png",
                f"Daily penalty avoided by method at {pb:.0%} ({PRELIMINARY}; simulated expected "
                "values)"),
    ]  # fmt: skip
    s = summ[summ["mode"] == "hours"]
    allb = pd.DataFrame(
        [
            {
                "method": METHOD_LABELS[m],
                **{
                    f"{b:.0%}": eur_ci(r["daily_penalty_avoided"], r["daily_penalty_avoided_lo"],
                                       r["daily_penalty_avoided_hi"])
                    for b in budgets
                    for r in [s[(s["method"] == m) & (s["budget"] == b)].iloc[0]]
                },
            }
            for m in METHOD_ORDER
            if m in set(s["method"])
        ]
    )  # fmt: skip
    cnt = _diff(t, "risk_only", "penalty_avoided", pb, "count")
    lines += [
        "**Mean daily penalty avoided (EUR) at every budget** [day-bootstrap 95% CI]:",
        "",
        source(cfg, paths["stage2_sim_summary_s2_tune"]),
        df_to_markdown(allb),
        *figure(cfg, figs / "stage2_pa_vs_budget.png",
                "Mean daily penalty avoided against the budget, with 95% CIs"),
        f"**Count-budget check** ({pb:.0%}, every review counts as one trade): engine − "
        f"risk-only daily penalty avoided "
        f"{eur_ci(cnt['mean_daily_diff'], cnt['diff_lo'], cnt['diff_hi'], signed=True)} "
        f"({ci_word(cnt['diff_lo'], cnt['diff_hi'])}). " + source(cfg, paths["stage2_prelim_diffs"],
                                                                note="mode = count"),
        "",
    ]  # fmt: skip
    # 5.3 classification view
    cls = t["stage2_classification_s2_tune"].set_index("method")
    first = cls.iloc[0]
    cv = pd.DataFrame(
        [
            {
                "method": METHOD_LABELS[m] + (" (also expected-loss and random)"
                                              if m == "risk_only" else ""),
                "macro-F1 (5 classes)": dec(r["macro_f1"], 3),
                "cause-action accuracy [95% CI]": pct_ci(r["cause_action_accuracy"],
                                                         r["cause_action_accuracy_lo"],
                                                         r["cause_action_accuracy_hi"]),
                "escalation-tolerant [95% CI]": pct_ci(r["escalation_tolerant_accuracy"],
                                                       r["escalation_tolerant_lo"],
                                                       r["escalation_tolerant_hi"]),
                "closed as no_action": pct(r["no_action_share"]),
                "of those, really settled [95% CI]": pct_ci(
                    r["no_action_settled_share"], r["no_action_settled_lo"],
                    r["no_action_settled_hi"]) or "n/a",
            }
            for m, r in cls.iterrows()
        ]
    )  # fmt: skip
    lines += [
        "### 5.3 Classification view (O3)",
        "",
        f"On the {thousands(first['trades_in_F'])} trades that Stage 1 flags (`p_fail_final` ≥ "
        f"{inp['flagged_threshold']:.4f}, the F1-max threshold; {thousands(first['fails_in_F'])} "
        "fail), every method gives each trade one of the five actions, without the capacity "
        "step. The true class is no_action for a trade that settles, else the action of its "
        "reason. Cause-action accuracy: among the failing trades a method acts on, the share "
        "whose action is the true reason's action; escalation-tolerant: the same, but escalate "
        "also counts as right for any cause (operations can resolve any cause). A value-based \"No action\" on a small "
        "failing trade lowers macro-F1 by design.",
        "",
        source(cfg, paths["stage2_classification_s2_tune"]),
        df_to_markdown(cv),
        f"Multi-class XGBoost: val_tune log loss {mc['val_tune_log_loss']:.4f}, macro-F1 "
        f"{mc['val_tune_macro_f1']:.4f}.",
        "",
    ]
    # 5.4 O5
    eng = cls.loc["engine"]
    o5 = pd.DataFrame(
        [
            {
                "budget": f"{b:.0%}",
                "hours per prevented fail [95% CI]": num_ci2(
                    r["hours_per_prevented_fail"], r["hours_per_prevented_fail_lo"],
                    r["hours_per_prevented_fail_hi"]),
                "escalation rate (of reviews) [95% CI]": pct_ci(
                    r["escalation_rate"], r["escalation_rate_lo"], r["escalation_rate_hi"]),
                "wasted reviews (trade settles) [95% CI]": pct_ci(
                    r["wasted_share"], r["wasted_share_lo"], r["wasted_share_hi"]),
                "share of the oracle's penalty avoided [95% CI]": pct_ci(
                    r["share_of_oracle"], r["share_of_oracle_lo"], r["share_of_oracle_hi"]),
            }
            for b in budgets
            for r in [_summ(t, "engine", b)]
        ]
    )  # fmt: skip
    lines += [
        "### 5.4 Operational efficiency (O5), the engine",
        "",
        source(cfg, paths["stage2_sim_summary_s2_tune"]),
        df_to_markdown(o5),
        f"Of the flagged trades, the engine closes {pct(eng['no_action_share'])} as \"No "
        f"action\"; {pct_ci(eng['no_action_settled_share'], eng['no_action_settled_lo'], eng['no_action_settled_hi']) or 'n/a'}"
        " of those really settle. " + source(cfg, paths["stage2_classification_s2_tune"]),
        "",
    ]  # fmt: skip
    # 5.5 component checks
    abl = t["stage2_prelim_ablation"]
    a = abl[abl["budget"] == pb]
    names = {x: n for x, n, _ in ABLATIONS}
    atab = pd.DataFrame(
        {
            "variant": [f"{v} {names[v]}" for v in a["variant"]],
            "Δ daily net saving (EUR) [95% CI]": [eur_ci(x, y, z, True) for x, y, z in zip(
                a["net_saving_diff"], a["net_saving_lo"], a["net_saving_hi"], strict=True)],
            "Δ daily penalty avoided (EUR) [95% CI]": [eur_ci(x, y, z, True) for x, y, z in zip(
                a["penalty_avoided_diff"], a["penalty_avoided_lo"], a["penalty_avoided_hi"],
                strict=True)],
            "Δ daily fails prevented [95% CI]": [num_ci2(x, y, z, 2, True) for x, y, z in zip(
                a["fails_prevented_diff"], a["fails_prevented_lo"], a["fails_prevented_hi"],
                strict=True)],
        }
    )  # fmt: skip
    ct, rs, es = (t["stage2_prelim_confidence"], t["stage2_prelim_rule_support"],
                  t["stage2_prelim_escalation"])  # fmt: skip

    def acc(df, group):
        r = df[df["group"] == group]
        if r.empty:
            return "n/a"
        r = r.iloc[0]
        if not r["failed_trades"]:
            return "n/a (n = 0)"
        return f"{pct_ci(r['accuracy'], r['lo'], r['hi'])} (n = {thousands(r['failed_trades'])})"

    tr, ag, et = f["confidence_trend"], f["agree_vs_conflict"], f["escalation_test"]
    cd = f["conflict_detail"]
    checks = pd.DataFrame(
        [
            {"check (failed trades of s2_tune)": "reason accuracy by confidence: low / medium / "
             "high", "result [Wilson 95% CI]": " / ".join(acc(ct, g) for g in
                                                          ("low", "medium", "high")),
             "indicative test": f"Cochran–Armitage trend z = {tr['z']:.2f}, p = {p_txt(tr['p'])}",
             "preview of": "RH5 (trend)"},
            {"check (failed trades of s2_tune)": "reason accuracy by rule support: agree / "
             "conflict / none", "result [Wilson 95% CI]": " / ".join(acc(rs, g) for g in
                                                                     ("agree", "conflict",
                                                                      "none")),
             "indicative test": f"agree vs conflict: {ag['test']}, p = {p_txt(ag['p'])}",
             "preview of": "RH5 (agreement)"},
            {"check (failed trades of s2_tune)": "reason accuracy: "
             + " / ".join(str(g).replace("3-4", "3–4") for g in es["group"]),
             "result [Wilson 95% CI]": " / ".join(acc(es, g) for g in es["group"]),
             "indicative test": f"{et['test']}, p = {p_txt(et['p'])}",
             "preview of": "RH4"},
        ]
    )  # fmt: skip
    cal = t["stage2_prelim_calibration"]
    overall = cal.iloc[0]
    lines += [
        "### 5.5 Component checks",
        "",
        f"**Ablation preview at {pb:.0%}** (each variant minus the full engine; a negative "
        "difference means the component helps):",
        "",
        source(cfg, paths["stage2_prelim_ablation"]),
        df_to_markdown(atab),
        *figure(cfg, figs / f"stage2_ablation_{pb * 100:g}pct.png",
                f"Ablation preview at {pb:.0%}: daily net saving minus the full engine's"),
        source(cfg, paths["stage2_prelim_confidence"], paths["stage2_prelim_rule_support"],
               paths["stage2_prelim_escalation"], paths["results"]),
        df_to_markdown(checks),
        f"Conflict trades (kept rules fire only for causes other than r1): "
        f"{thousands(cd['conflict_trades'])}, of which the engine escalated "
        f"{pct(cd['conflict_escalated_share']) or 'n/a'}.",
        "",
        *figure(cfg, figs / "stage2_accuracy_confidence_rules.png",
                "Reason accuracy on failed trades by confidence level and by rule support"),
        f"**Calibration check:** on s2_tune the mean `p_fail_final` is "
        f"{pct(overall['mean_p_fail'], 2)} against an observed fail rate of "
        f"{pct_ci(overall['observed_fail_rate'], overall['observed_lo'], overall['observed_hi'], 2)}"
        f" (predicted ÷ observed {dec(overall['ratio_predicted_to_observed'])}; per asset class "
        "in the preliminary report). " + source(cfg, paths["stage2_prelim_calibration"]),
        "",
    ]  # fmt: skip
    # 5.6 worked trades
    wrows = []
    for w in f["worked"]:
        if w.get("missing"):
            wrows.append({"action": w["action"], "trade": "never occurs on s2_tune"})
            continue
        acts = w["actions"]
        key = w["action"] if w["action"] in acts else max(acts, key=lambda k: acts[k]["nb"])
        v = acts[key]
        bep = v["be_p"]
        wrows.append(
            {
                "action": w["action"],
                "trade": str(w["trade_id"]),
                "asset class": w["asset_class"],
                "notional (EUR)": eur(w["notional"]),
                "P(fail)": f"{w['p_fail']:.4f}",
                "confidence": w["confidence"],
                "reason code": w["reason_code"],
                "NB of the action (EUR)": f"{v['nb']:,.2f}".replace("-", "−")
                + ("" if key == w["action"] else
                                                               f" ({key})"),
                "break-even notional": eur(v["be_notional"]) if np.isfinite(v["be_notional"])
                else "never",
                "break-even P(fail)": "never" if not np.isfinite(bep) else f"{bep:.4f}",
            }
        )  # fmt: skip
    lines += [
        "### 5.6 Worked trades",
        "",
        "One trade per action, picked deterministically (the trade whose NB is closest to that "
        "action's median NB; for no_action, the best NB over the four actions, shown in "
        "brackets). Every intermediate number is in the preliminary report, section 6.",
        "",
        source(cfg, paths["results"], note="worked"),
        df_to_markdown(pd.DataFrame(wrows)),
        "### 5.7 What these results do and do not show",
        "",
    ]
    lines += _what_it_shows(f, summ, diffs, abl,
                            float(cfg["stage2"]["tuning"]["max_escalation_share"]))[2:]
    return lines


def section_limits_timeline(cfg: Config, inp: dict) -> list[str]:
    chk = inp["t"]["stage2_input_check"]
    shift = chk[chk["check"].str.contains("fail rate")].set_index(["check", "split"])["value"]

    def rate(check, split):
        try:
            return pct(float(shift.loc[(check, split)]), 2)
        except (KeyError, ValueError):
            return "?"

    f, t = inp["f"], inp["t"]
    pb = f["primary_budget"]
    eng = _summ(t, "engine", pb)
    esc_cap = float(cfg["stage2"]["tuning"]["max_escalation_share"])
    trials = t["stage2_multiclass_xgb_trials"]
    cap_rounds = int(cfg["reason"]["max_estimators"])
    at_cap = int((trials["n_rounds"] >= cap_rounds - 1).sum())
    timeline = pd.DataFrame(
        [
            {"when ([STUDENT] adjust)": "by 27 Dec 2026", "work": "tuning on s2_tune and one "
             "honest validation on s2_holdout, then the engine freeze. Tuning targets: the "
             f"escalation share of reviews ({pct(eng['escalation_rate'])} at {pb:.0%}, cap "
             f"{esc_cap:.0%}) and the reviews on trades that settle anyway "
             f"({pct(eng['wasted_share'])}). Before the final, raise the multi-class XGBoost's "
             f"{cap_rounds:,}-round cap (logged as a deviation, D-061)"},
            {"when ([STUDENT] adjust)": "28 Dec 2026 – 12 Jan 2027", "work": "the one-time test "
             "evaluation, with verdicts for RH1–RH6, and engine vs expected-loss as a key "
             "comparison (outside the pre-registered families, so reported as an added, "
             "logged comparison); the agent layer (LangGraph orchestration, "
             "local SLM notes, the faithfulness checker, human approval and the audit log; O4)"},
            {"when ([STUDENT] adjust)": "12 – 21 Jan 2027", "work": "agent evaluation and the "
             "experiments: ablation, sensitivity with the misspecified mode, decision stability "
             "and the robust variant, the base-rate update, joint vs two-step optimisation, the "
             "T+1 what-if, the reason mix, and Stage 1 model choice in money"},
            {"when ([STUDENT] adjust)": "19 – 31 Jan 2027", "work": "integration and the final "
             "report"},
        ]
    )  # fmt: skip
    return [
        "## 6. Limitations so far",
        "",
        "- **Synthetic data and generator circularity.** The labels come from a generator that "
        "uses the same kind of attributes the models see, so the models may partly learn the "
        "generator back. Absolute numbers are upper bounds; the conclusions rest on relative "
        "comparisons between methods.",
        "- **Shared assumptions.** The engine and the simulator use the same cost assumptions, "
        "which favours the engine. The final adds a misspecified mode in which only the "
        "simulator changes them (RH6).",
        "- **No days-late data.** The dataset has no actual settlement date, so days late, "
        "action costs and effectiveness are assumptions, and every money figure is an expected "
        "value, not an observed outcome.",
        f"- **Escalations and wasted reviews.** At {pb:.0%}, "
        f"{pct(eng['escalation_rate'])} of the engine's reviews are escalations, above the "
        f"pre-registered tuning cap of {esc_cap:.0%}, and {pct(eng['wasted_share'])} of its "
        "reviews are on trades that settle anyway. "
        + source(cfg, inp["paths"]["stage2_sim_summary_s2_tune"]),
        f"- **The multi-class XGBoost baseline may be under-trained:** {at_cap} of "
        f"{len(trials)} tuning trials reached the {cap_rounds:,}-round cap (D-061), so the "
        "engine's lead over it may be overstated. "
        + source(cfg, inp["paths"]["stage2_multiclass_xgb_trials"]),
        f"- **One development month.** s2_tune has {inp['f']['days']} settlement days, so the "
        "tests have little power; the results are previews.",
        "- **SHAP from XGBoost only.** The SHAP columns come from XGBoost, also for trades whose "
        "`p_fail_final` comes from TabPFN.",
        f"- **Fail-rate shift.** val_cal {rate('fail rate (D-039)', 'val_cal')}, test "
        f"{rate('fail rate (D-039)', 'test')}, test months 22–23 "
        f"{rate('fail rate, months 22-23 (D-039)', 'test')} "
        f"{source(cfg, inp['paths']['stage2_input_check'])}. The engine's money values scale "
        "with P(fail), so the final checks a time-respecting base-rate update (N7).",
        "- **Not claimed:** real euros saved, catching fails with no visible reason (the "
        "dataset's hard case H4), or that any single technique is new.",
        "",
        "## 7. Remaining work and timeline (to 31 Jan 2027)",
        "",
        df_to_markdown(timeline),
    ]


def references(cfg: Config) -> list[str]:
    rev = str(cfg["data"]["hf_revision"])[:12]
    refs = [
        f"Hugging Face dataset `{cfg['data']['hf_repo']}` (synthetic trade settlement fails), "
        f"revision `{rev}`, MIT licence. "
        f"https://huggingface.co/datasets/{cfg['data']['hf_repo']} [verify]",
        "Commission Delegated Regulation (EU) 2017/389, supplementing Regulation (EU) No "
        "909/2014 (CSDR) as regards the parameters for the calculation of cash penalties for "
        "settlement fails. EUR-Lex. [verify; check for later amendments]",
        "Chow (1970), on the reject option. IEEE Transactions on Information Theory. [verify: "
        "full citation]",
        "Bertsimas and Kallus (2020), \"From predictive to prescriptive analytics\". Management "
        "Science. [verify: full citation]",
        "Elmachtoub and Grigas (2022), \"Smart 'predict, then optimize'\". Management Science. "
        "[verify: full citation]",
        "Dantzig (1957), on the greedy solution of the knapsack problem. Operations Research. "
        "[verify: full citation]",
        "Savage (1951), on minimax regret. Journal of the American Statistical Association. "
        "[verify: full citation]",
        "Methods and tools named in the Stage 1 reports, cited there without a reference: "
        "XGBoost; TabPFN (Prior Labs, through its cloud API); SHAP (TreeSHAP); Optuna; the "
        "Wilson score interval; DeLong's test; Holm's step-down adjustment. [STUDENT: add the "
        "citations; verify each]",
    ]
    return ["## References", "", *[f"{i}. {r}" for i, r in enumerate(refs, 1)], ""]


def student_todo(cfg: Config) -> pd.DataFrame:
    """Every [STUDENT] item: fixed items of this report plus the placeholders left in the
    Stage 1 reports and the generated Stage 2 documents (scanned, not retyped)."""
    rows = [
        ("this report", "Fill in the front matter: name, ID, supervisor, date."),
        ("this report", "Review, verify and rewrite the whole draft in your own words."),
        ("this report", "Check every reference marked [verify]; add the citations of the "
         "methods and tools."),
        ("this report", "Adjust the timeline of section 7."),
        ("docs/stage2_theory.md", "Check the proofs of Propositions 1–3 and rewrite them."),
        ("configs/stage2.yaml", "Confirm the ETF and repo penalty rates (marked \"to confirm\") "
         "and check EUR-Lex for an act amending 2017/389 (ESMA's technical advice of November "
         "2024 proposed higher rates)."),
        ("docs/stage2_assumptions.md", "Confirm the action costs, hours and effectiveness, and "
         "the days late per reason (all assumptions)."),
        ("reports/VERIFICATION.md", "The open items of \"What is still missing\" (Stage 1)."),
    ]  # fmt: skip
    found: dict[str, list[str]] = {}  # item text -> where it appears
    scan = sorted((cfg.root / "reports").glob("0*.md")) + [
        cfg.root / "reports" / "stage1_summary.md",
        cfg.root / "docs" / "stage2_assumptions.md",
    ]
    for p in scan:
        if not p.exists():
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            where = f"{repo_rel(cfg, p)}:{i}"
            marks = [m.group(0) for m in re.finditer(r"\[STUDENT[^\]]*\]", line)]
            longest = max(marks, key=len) if marks else ""
            if longest == "[STUDENT]":  # a bare mark: the rest of its sentence says what to do
                clean = re.sub(r"[*`]", "", line)
                start = clean.find("[STUDENT]")
                end = clean.find(".", start)
                longest = clean[start: end + 1 if end > 0 else None].strip(" |")
            if re.search(r"template for the student", line, flags=re.I):
                longest = line.strip("# ").strip()
            if longest:
                found.setdefault(longest, []).append(where)
    for text, wheres in found.items():
        rows.append((", ".join(wheres), text))
    return pd.DataFrame(rows, columns=["where", "item"])


def appendices(cfg: Config, inp: dict) -> list[str]:
    t, paths = inp["t"], inp["paths"]
    rules = t["stage2_rules_train"]
    full = pd.DataFrame(
        {
            "rule": rules["id"],
            "cause": rules["cause"],
            "condition": rules["condition"],
            "trades fired": rules["trades_fired"].map(thousands),
            "fails fired": rules["fails_fired"].map(thousands),
            "precision [95% CI]": [pct_ci(a, b, c) for a, b, c in zip(
                rules["precision"], rules["precision_lo"], rules["precision_hi"], strict=True)],
            "base share": rules["base_share"].map(pct),
            "lift (lower)": rules["lift_lower"].map(dec),
            "coverage": rules["coverage"].map(pct),
            "Cramér's V [95% CI]": [num_ci(a, b, c, 3) if pd.notna(a) else "" for a, b, c in zip(
                rules["cramers_v"], rules["cramers_v_lo"], rules["cramers_v_hi"], strict=True)],
            "p (Holm)": rules["p_holm"].map(p_txt),
            "kept": rules["kept"].map(yes),
        }
    )  # fmt: skip
    f = inp["f"]
    dt = decision_table_frame(cfg, float(f["high_value_limit"]))
    prereg_text = Path(paths["prereg"]).read_text(encoding="utf-8")
    h = re.search(r"hash \(SHA-256[^`]*`([0-9a-f]{64})`", prereg_text)
    from settlefail.stage2 import io as s2io

    commit = s2io.tag_commit(cfg, "stage2-prereg")
    kc = inp["kept"]["keep_criteria"]
    grid = cfg["stage2"]["tuning"]["grid"]
    fam = pd.DataFrame(FAMILIES, columns=["family", "hypotheses", "test"])
    abl = pd.DataFrame(ABLATIONS, columns=["id", "variant", "change"])
    todo = student_todo(cfg)
    return [
        "## Appendix A. The evidence rules (train)",
        "",
        source(cfg, paths["stage2_rules_train"]),
        df_to_markdown(full),
        "## Appendix B. The decision table",
        "",
        source(cfg, cfg.root / "docs" / "stage2_decision_table.md"),
        df_to_markdown(dt),
        "## Appendix C. Assumptions",
        "",
        source(cfg, cfg.root / "configs" / "stage2.yaml",
               note="the same table as docs/stage2_assumptions.md"),
        df_to_markdown(assumption_rows(cfg)),
        "## Appendix D. Pre-registration summary",
        "",
        f"- Tag `stage2-prereg` on commit `{(commit or 'missing')[:12]}`; the full document is "
        "`docs/stage2_preregistration.md`"
        + (f" (hash of the pre-registered files `{h.group(1)[:16]}…`)." if h else "."),
        f"- Keep criteria of the rules: at least {kc['min_fired_fails']} fired fails, precision "
        f"lower bound ≥ {kc['min_precision_lower']:g}, lower bound ≥ {kc['min_lift_lower']:g} × "
        "base share.",
        "- Tuning grid (final, on s2_tune only): "
        + "; ".join(f"{k} {v}" for k, v in grid.items())
        + f"; objective {cfg['stage2']['tuning']['objective']}, escalations at most "
        f"{cfg['stage2']['tuning']['max_escalation_share']:.0%} of reviews.",
        "- Hypotheses RH1–RH6: section 4.8. Test families (final; α = 0.05, Holm within each "
        "family; two-sided tests with the direction checked by the mean daily difference; "
        "Fisher's exact test when an expected count is below 5):",
        "",
        df_to_markdown(fam),
        "Ablation variants:",
        "",
        df_to_markdown(abl),
        "## Appendix E. Student to-do list",
        "",
        "Every `[STUDENT]` item, including the unfilled templates of the Stage 1 reports (kept "
        "out of the main text).",
        "",
        df_to_markdown(todo),
    ]


def render_midterm(cfg: Config, inp: dict) -> str:
    lines: list[str] = []
    for part in (front_matter, section_intro, section_data, section_stage1, section_stage2,
                 section_results, section_limits_timeline):  # fmt: skip
        lines += part(cfg, inp)
    lines += references(cfg)
    lines += appendices(cfg, inp)
    return "\n".join(lines).rstrip() + "\n"


def export_docx(md_path: Path) -> Path | None:
    """``midterm_report.docx`` with pandoc, only if pandoc is already installed."""
    exe = shutil.which("pandoc")
    if exe is None:
        log.info("pandoc is not installed: no .docx export (nothing is installed for it).")
        return None
    out = md_path.with_suffix(".docx")
    subprocess.run([exe, md_path.name, "-o", out.name, "--resource-path", "."],
                   cwd=md_path.parent, check=True)  # fmt: skip
    return out


def build_midterm(cfg: Config) -> tuple[Path, Path | None, list[Path]]:
    """Write reports/midterm_report.md (and the .docx if pandoc is installed); returns the
    report, the .docx or None, and every artifact the report read."""
    inp = load_inputs(cfg)
    text = render_midterm(cfg, inp)
    path = cfg.reports_dir / "midterm_report.md"
    write_text(path, text)
    return path, export_docx(path), [Path(x) for x in inp["paths"].values()]
