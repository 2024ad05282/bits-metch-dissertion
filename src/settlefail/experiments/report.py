"""``reports/06_tabpfn_study.md`` (Phase 10, deliverable D4), rendered only from saved artifacts.

Every number comes from ``outputs/study/<experiment>.json``, the ``tables/study_*.csv`` tables, the
Phase 9 test summary or the TabPFN job records; an experiment that has not finished yet is listed
as such. The report ends with a rule-based *draft* guideline for the student to rewrite.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from settlefail.config import Config
from settlefail.evaluation import phase9
from settlefail.evaluation.report import _metric_name9, _p, fig, header, md
from settlefail.experiments import ORDER
from settlefail.experiments import common as c
from settlefail.utils.io import fmt_ci, read_json, write_text

MODEL = {
    "lr": "Logistic regression",
    "xgb": "XGBoost",
    "tabpfn": "TabPFN",
    "tabpfn_best": "TabPFN, best selected context",
}
LOWER_BETTER = {"brier", "ece_mass", "ece_width"}
TITLES = {
    "learning-curve": "Learning curve (equal data)",
    "failure-rate": "Failure-rate sweep (equal data)",
    "cold-start": "Cold start (equal data)",
    "drift": "Drift: static vs rolling context",
    "context-selection": "Context selection (practical)",
    "calibration": "Calibration before and after",
}
SECTION = {name: i + 2 for i, name in enumerate(TITLES)}  # section 1 is the setup
DRIFT_ORDER = {"static, full train": 0, "static, recent": 1, "rolling (monthly refresh)": 2}


def report_path(cfg: Config) -> Path:
    return cfg.reports_dir / "06_tabpfn_study.md"


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def _summary(cfg: Config, exp: str) -> dict | None:
    path = c.summary_path(cfg, exp)
    return read_json(path) if path.exists() else None


def _table(cfg: Config, exp: str, what: str) -> pd.DataFrame | None:
    path = cfg.tables_dir / f"{c.table_name(exp, what)}.csv"
    return pd.read_csv(path) if path.exists() else None


def _settings(cfg: Config) -> tuple[int, float]:
    ev = cfg["evaluation"]
    return int(ev["bootstrap_B"]), float(ev["alpha"])


def _exp_B(cfg: Config, exp: str) -> int:
    """The replicates an experiment's saved results used (D-039), else the configured value."""
    s = _summary(cfg, exp) or {}
    return int(s.get("bootstrap_B") or c.experiment_cfg(cfg, exp)["evaluation"]["bootstrap_B"])


def _ci_cell(r) -> str:
    return fmt_ci(float(r["estimate"]), float(r["lo"]), float(r["hi"]))


def _diff(r) -> str:
    return f"{r['diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]"


def _sign(r, alpha: float) -> int:
    """+1 if model A is significantly better (Holm-adjusted, CI excluding zero), -1 if B is."""
    if not (np.isfinite(r["p_holm"]) and r["p_holm"] < alpha):
        return 0
    better = -1 if r["metric"] in LOWER_BETTER else 1
    if r["lo"] > 0:
        return better
    if r["hi"] < 0:
        return -better
    return 0


def _verdict(r, alpha: float, a: str, b: str) -> str:
    s = _sign(r, alpha)
    return f"{a} better" if s > 0 else f"{b} better" if s < 0 else "no significant difference"


def _comparisons(
    df: pd.DataFrame, labels: dict[str, str], B: int, alpha: float, names=None
) -> pd.DataFrame:
    """A comparisons table: the label columns, then A - B with its CI, Holm p and verdict."""
    names = names or (lambda x: MODEL.get(x, x))
    out = pd.DataFrame({title: df[col].to_numpy() for col, title in labels.items()})
    out["A - B"] = [
        f"{names(a)} - {names(b)}" for a, b in zip(df["model_a"], df["model_b"], strict=True)
    ]
    out["metric"] = [_metric_name9(m) for m in df["metric"]]
    out["A"] = [f"{v:.4f}" for v in df["a"]]
    out["B"] = [f"{v:.4f}" for v in df["b"]]
    out["difference [95% CI]"] = [_diff(r) for _, r in df.iterrows()]
    out["p (Holm)"] = [_p(v, B) for v in df["p_holm"]]
    if "p_holm_d038" in df.columns:  # learning curve and drift: the D-038 grouping beside it
        out["p (Holm, D-038 grouping)"] = [_p(v, B) for v in df["p_holm_d038"]]
    out["verdict"] = [
        _verdict(r, alpha, names(r["model_a"]), names(r["model_b"])) for _, r in df.iterrows()
    ]
    return out


def _grid(
    metrics: pd.DataFrame,
    index: list[str],
    column: str,
    metric: str,
    order: list[str],
    keys: dict | None = None,
) -> pd.DataFrame:
    """One metric as a grid: rows = ``index`` values, one column per ``column`` value; ``keys``
    maps an index column to a sort key (value -> number)."""
    part = metrics[metrics["metric"] == metric].copy()
    part["cell"] = [_ci_cell(r) for _, r in part.iterrows()]
    grid = part.pivot_table(index=index, columns=column, values="cell", aggfunc="first")
    cols = [m for m in order if m in grid.columns]
    grid = grid[cols].rename(columns=lambda m: MODEL.get(m, m)).reset_index()
    grid.columns.name = None
    if keys:
        grid = grid.sort_values(
            index, key=lambda col: col.map(keys[col.name]) if col.name in keys else col
        )
    return grid.reset_index(drop=True).fillna("")


def _rows_key(text: str) -> int:
    return int(str(text).split()[0].replace(",", ""))


def _share_key(text: str) -> float:
    return -float(str(text).rstrip("%"))


def _status_rows(cfg: Config) -> pd.DataFrame:
    rows = []
    for exp in ORDER:
        s = _summary(cfg, exp)
        jobs = _table(cfg, exp, "jobs")
        if s is None:
            status = "not run yet" if jobs is None else "started, not finished"
        elif s.get("complete"):
            status = "complete"
        else:
            status = "stopped (run again)"
        tokens = (
            int(pd.to_numeric(jobs["tokens_used"], errors="coerce").fillna(0).sum())
            if jobs is not None
            else 0
        )
        rows.append(
            {
                "experiment": exp,
                "section": SECTION[exp],
                "status": status,
                "TabPFN jobs": 0 if jobs is None else len(jobs),
                "tokens of its jobs": f"{tokens:,}",
            }
        )
    return pd.DataFrame(rows)


def _not_ready(cfg: Config, exp: str) -> list[str]:
    s = _summary(cfg, exp)
    why = "has not been run yet" if s is None else "has not finished yet (stopped; run it again)"
    return [f"*This experiment {why}: `experiment {exp}`.*", ""]


# --------------------------------------------------------------------------------------
# 1. setup
# --------------------------------------------------------------------------------------
def _setup(cfg: Config) -> list[str]:
    B, alpha = _settings(cfg)
    e = cfg["experiments"]
    t = read_json(phase9.summary_path(cfg, "test"))
    s = t["sample"]
    status = _status_rows(cfg)
    spent = c.spent_tokens(cfg)
    approved = int(e["approved_tokens"])
    tab_seeds = e.get("tabpfn_seeds") or {}
    fewer = ", ".join(f"{int(k):,} rows: seeds {v}" for k, v in tab_seeds.items())
    more_B = {x: _exp_B(cfg, x) for x in (e.get("bootstrap_B") or {}) if _exp_B(cfg, x) != B}
    more_B_text = "".join(
        f"; {TITLES[x].lower()}: B = {b:,}" for x, b in more_B.items() if x in TITLES
    )
    out = [
        "## 1. Setup",
        "",
        f"- **Evaluation set.** Every experiment scores the Phase 9 comparison sample of test: "
        f"{s['rows']:,} trades ({s['fails']:,} fails, {100 * s['fail_rate']:.2f}%), the same "
        f"fraction from each of the {s['days']} settlement days. These are the rows of the Phase 9 "
        "head-to-head comparisons. Cold start and drift score the sample's rows of one asset class "
        "or one month.",
        "- **Nothing is tuned or selected on test.** LR's C and XGBoost's settings come from "
        f"val_tune (a light TPE search of {int(e['xgb_trials'])} trials, the spec's search space, "
        "early stopping on val_tune); thresholds come from a uniform "
        f"{int(e['threshold_rows']):,}-trade subsample of val_cal (raw scores; F1-max, Youden's J "
        "and precision >= 0.5 rules) and are applied unchanged to test.",
        f"- **Seeds** {list(e['seeds'])}; each seed draws its own training rows. TabPFN uses "
        f"fewer seeds where the budget required it ({fewer or 'none'}); cold start uses seeds "
        f"{list(e.get('cold_start_seeds', e['seeds']))}. A result over seeds is the mean over "
        "seeds; its 95% CI comes from the Phase 9 day-blocked, month-stratified bootstrap "
        f"(B = {B:,}{more_B_text}) with the mean taken inside every replicate.",
        "- **Comparisons** are paired (the same bootstrap replicates for both models), with Holm's "
        "adjustment over each experiment's table, the family planned before the study ran "
        f"(D-036; alpha = {alpha:g}). A bootstrap p is never below 1/B, so with B = 1,000 Holm "
        "over the learning curve's 54 comparisons could never reach alpha; the learning curve "
        "and drift therefore use more replicates (D-039). Their tables also show, beside this "
        "primary p, the grouping used in stage1-v1.0 (D-038: one family per model pair in the "
        "learning curve; TabPFN vs XGBoost, and settings within a model, in drift), which was "
        "chosen after the first results were seen. A bootstrap p of 0 is shown as p < 1/B. A "
        "verdict says *better* only when the primary Holm-adjusted p is below alpha and the 95% "
        "CI of the difference excludes zero.",
        "- **Equal data** (the learning curve, the failure-rate sweep, cold start and the drift "
        "refits): XGBoost's training rows are exactly TabPFN's context rows, and each model's "
        "preprocessor is fitted on them. **Practical** (context selection): TabPFN's context "
        "differs from XGBoost's training set.",
        f"- **TabPFN** runs through the Prior Labs API ({cfg['tabpfn']['model_path']}, "
        f"{int(cfg['tabpfn']['n_estimators'])} estimators), contexts from train rows only (drift: "
        "rows whose outcome was known before the month started). Every job was priced for free "
        "before it ran. The student approved the plan at checkpoint 6 (decision D-035): "
        f"{approved:,} tokens; the Phase 10 jobs have used {spent:,}.",
        "",
        md(status),
    ]
    return out


# --------------------------------------------------------------------------------------
# 2. learning curve
# --------------------------------------------------------------------------------------
def _learning_curve(cfg: Config) -> list[str]:
    exp = "learning-curve"
    out = [f"## {SECTION[exp]}. {TITLES[exp]}", ""]
    s = _summary(cfg, exp)
    if not s or not s.get("complete"):
        return out + _not_ready(cfg, exp)
    _, alpha = _settings(cfg)
    B = _exp_B(cfg, exp)
    m = _table(cfg, exp, "metrics")
    comp = _table(cfg, exp, "comparisons")
    wil = _table(cfg, exp, "wilcoxon")
    order = ["lr", "xgb", "tabpfn"]
    m["training rows"] = [
        f"{int(n):,}" + (" (full train)" if p == "full train" else "")
        for n, p in zip(m["size"], m["point"], strict=True)
    ]
    m = m.sort_values("size", kind="stable")
    seeds_tab = {str(k): v for k, v in s["tabpfn_seeds"].items()}
    lean = [k for k, v in seeds_tab.items() if len(v) < len(s["seeds"])]
    out += [
        f"For each size, the training rows are drawn from train at the natural fail rate (fails "
        "and non-fails each spread over month x asset class). LR, XGBoost and TabPFN see exactly "
        "these rows; the full-train point is the frozen Phase 4 models and the Phase 9 headline "
        "TabPFN run (no new API call). Means over seeds "
        f"{s['seeds']}"
        + (
            f"; TabPFN at {', '.join(f'{int(k):,}' for k in lean)} rows used seed(s) "
            f"{', '.join(str(seeds_tab[k]) for k in lean)} only (budget, D-035), and its "
            "comparisons use the common seeds."
            if lean
            else "."
        ),
        "",
        "**PR-AUC** (test comparison sample, mean over seeds, 95% CI):",
        "",
        md(_grid(m, ["training rows"], "model", "pr_auc", order, {"training rows": _rows_key})),
        "**Top-1% capture** (share of the sample's fails among the 1% highest scores of each "
        "settlement day):",
        "",
        md(
            _grid(
                m, ["training rows"], "model", "top1_capture", order, {"training rows": _rows_key}
            )
        ),
        "**At the val_cal F1-max threshold** (F1, precision, recall):",
        "",
    ]
    for metric in ("f1_max:f1", "f1_max:precision", "f1_max:recall"):
        g = _grid(m, ["training rows"], "model", metric, order, {"training rows": _rows_key})
        g.insert(1, "metric", _metric_name9(metric))
        out.append(md(g))
    out += [
        fig(
            c.figure_name(exp),
            "Learning curve: PR-AUC, top-1% capture and F1 vs training rows (log scale), "
            "mean over seeds with 95% CI bands",
        ),
        f"**Paired comparisons** (B = {B:,}; p (Holm): Holm over all {len(comp)} comparisons of "
        "this table, as planned, the primary result; beside it the D-038 grouping, Holm within "
        "each model pair; D-039):",
        "",
        md(
            _comparisons(
                comp.assign(rows=[f"{int(v):,}" for v in comp["size"]]),
                {"rows": "training rows", "seeds": "seeds"},
                B,
                alpha,
            )
        ),
    ]
    if wil is not None and len(wil):
        w = pd.DataFrame(
            {
                "training rows": [f"{int(v):,}" for v in wil["size"]],
                "seeds": wil["seeds"],
                "TabPFN better": wil["a_better"],
                "XGBoost better": wil["b_better"],
                "median difference": [f"{v:+.4f}" for v in wil["median_diff"]],
                "Wilcoxon p": [f"{v:.3g}" for v in wil["p"]],
            }
        )
        out += [
            "**Per-seed PR-AUC, TabPFN vs XGBoost** (Wilcoxon signed-rank over seeds; with five "
            "seeds the smallest possible two-sided p is 0.0625, so this test can only show "
            "consistency, not significance):",
            "",
            md(w),
        ]
    out += _lc_sentences(comp, alpha)
    return out


def _lc_sentences(comp: pd.DataFrame, alpha: float) -> list[str]:
    part = comp[
        (comp["model_a"] == "tabpfn") & (comp["model_b"] == "xgb") & (comp["metric"] == "pr_auc")
    ]
    lines = []
    for _, r in part.sort_values("size").iterrows():
        v = _verdict(r, alpha, "TabPFN", "XGBoost")
        lines.append(f"- {int(r['size']):,} rows: TabPFN - XGBoost PR-AUC {_diff(r)}: {v}.")
    return ["**Reading (generated from the table above):**", "", *lines, ""] if lines else []


# --------------------------------------------------------------------------------------
# 3. failure-rate sweep
# --------------------------------------------------------------------------------------
def _failure_rate(cfg: Config) -> list[str]:
    exp = "failure-rate"
    out = [f"## {SECTION[exp]}. {TITLES[exp]}", ""]
    s = _summary(cfg, exp)
    if not s or not s.get("complete"):
        return out + _not_ready(cfg, exp)
    B, alpha = _settings(cfg)
    m = _table(cfg, exp, "metrics")
    comp = _table(cfg, exp, "comparisons")
    m["training fail share"] = [f"{100 * v:g}%" for v in m["fail_share"]]
    m = m.sort_values("fail_share", ascending=False, kind="stable")
    keys = {"training fail share": _share_key}
    idx, models = ["training fail share"], ["xgb", "tabpfn"]
    pr = _grid(m[m["scores"] == "raw"], idx, "model", "pr_auc", models, keys)
    br = _grid(m[m["scores"] == "corrected"], idx, "model", "brier", models, keys)
    raw_br = _grid(m[m["scores"] == "raw"], idx, "model", "brier", models, keys)
    shares = s.get("actual_shares", {})
    actual = sorted({round(v, 6) for v in shares.values()})
    out += [
        f"{int(s['size']):,} training rows per seed with a fail share of "
        f"{', '.join(f'{100 * r:g}%' for r in s['rates'])} (non-fails subsampled; actual shares "
        f"{', '.join(f'{100 * v:.2f}%' for v in actual)}); the train fail rate is "
        f"{100 * s['train_fail_rate']:.2f}%. XGBoost keeps scale_pos_weight = 1, so the share "
        "itself is the treatment; TabPFN gets the same rows. Evaluation on the natural-rate test "
        "sample. The Brier score is shown after the prior correction from the training share back "
        "to the train fail rate (the spec's correction; it does not change PR-AUC).",
        "",
        "**PR-AUC** (raw scores):",
        "",
        md(pr),
        "**Brier after prior correction:**",
        "",
        md(br),
        "**Brier without the correction** (for reference: probabilities from enriched data are "
        "too high on natural-rate data):",
        "",
        md(raw_br),
        fig(
            c.figure_name(exp), "Failure-rate sweep: PR-AUC and corrected Brier per training share"
        ),
        "**Paired comparisons** (Holm over this table):",
        "",
        md(
            _comparisons(
                comp.assign(share=[f"{100 * v:g}%" for v in comp["fail_share"]]),
                {"share": "training fail share", "scores": "scores"},
                B,
                alpha,
            )
        ),
    ]
    return out


# --------------------------------------------------------------------------------------
# 4. cold start
# --------------------------------------------------------------------------------------
def _cold_start(cfg: Config) -> list[str]:
    exp = "cold-start"
    out = [f"## {SECTION[exp]}. {TITLES[exp]}", ""]
    s = _summary(cfg, exp)
    if not s or not s.get("complete"):
        return out + _not_ready(cfg, exp)
    B, alpha = _settings(cfg)
    m = _table(cfg, exp, "metrics")
    comp = _table(cfg, exp, "comparisons")
    fails = _table(cfg, exp, "added_fails")
    m["rows_added"] = m["rows_added"].astype(str)
    pr = m[m["metric"] == "pr_auc"].copy()
    pr["cell"] = [_ci_cell(r) for _, r in pr.iterrows()]
    added = [str(a) for a in s["rows_added"]]
    rows = []
    for cls in s["classes"]:
        part = pr[pr["class"] == cls]
        n = part.iloc[0]
        for a in [*added, "full"]:
            cells = {
                model: part.loc[(part["model"] == model) & (part["rows_added"] == a), "cell"]
                for model in ("xgb", "tabpfn")
            }
            rows.append(
                {
                    "held-out class": cls,
                    "test trades (fails)": f"{int(n['test_trades']):,} ({int(n['test_fails']):,})",
                    "rows of the class in training": (
                        "all (full train, frozen models)" if a == "full" else a
                    ),
                    "XGBoost": cells["xgb"].iloc[0] if len(cells["xgb"]) else "",
                    "TabPFN": cells["tabpfn"].iloc[0] if len(cells["tabpfn"]) else "",
                }
            )
    out += [
        f"For each {s['column']}, its trades are removed from train. Each seed ({s['seeds']}) "
        f"draws a base of {int(s['base_rows']):,} rows from the other classes (natural fail rate) "
        f"and adds back the first {', '.join(added)} rows of a random order of the class's train "
        "rows (nested). XGBoost's settings come from a light search on val_tune without the "
        "class, with the base rows; they are refitted on base + added rows. TabPFN gets the same "
        "rows as its context. Evaluation: the class's trades in the test comparison sample. The "
        "full-train rows are the frozen models, which saw the whole class in train (a reference, "
        "not equal data). The base has "
        f"{int(s['base_rows']):,} rows, so this is also a small-data comparison: read it next to "
        "the learning curve at that size.",
        "",
        "**PR-AUC on the held-out class** (mean over seeds, 95% CI):",
        "",
        md(pd.DataFrame(rows)),
        fig(c.figure_name(exp), "Cold start: PR-AUC on each held-out asset class vs rows added"),
    ]
    if fails is not None and len(fails):
        f = fails.pivot_table(
            index="class", columns="rows_added", values="fails_added_seed0", aggfunc="first"
        )
        f.columns = [f"{int(col)} rows" for col in f.columns]
        out += ["**Fails among the added rows** (seed 0):", "", md(f.reset_index())]
    out += [
        "**TabPFN - XGBoost, paired** (Holm over this table):",
        "",
        md(
            _comparisons(
                comp,
                {"class": "held-out class", "rows_added": "rows added", "seeds": "seeds"},
                B,
                alpha,
            )
        ),
    ]
    tally = (
        comp.assign(sign=[_sign(r, alpha) for _, r in comp.iterrows()])
        .groupby("rows_added")["sign"]
        .agg(
            tabpfn=lambda v: int((v > 0).sum()),
            xgb=lambda v: int((v < 0).sum()),
            neither=lambda v: int((v == 0).sum()),
        )
    )
    lines = [
        f"- {a} rows added: TabPFN better in {r['tabpfn']}, XGBoost better in {r['xgb']}, no "
        f"significant difference in {r['neither']} of {len(s['classes'])} classes."
        for a, r in tally.iterrows()
    ]
    out += ["**Reading (generated from the table above):**", "", *lines, ""]
    return out


# --------------------------------------------------------------------------------------
# 5. drift
# --------------------------------------------------------------------------------------
DRIFT_SETTINGS = {
    "static_full": "static, full train",
    "static_recent": "static, recent",
    "rolling": "rolling (monthly refresh)",
}


def _drift_name(x: str) -> str:
    model, _, setting = x.partition("@")
    return f"{MODEL.get(model, model)}, {DRIFT_SETTINGS.get(setting, setting)}"


def _drift(cfg: Config) -> list[str]:
    exp = "drift"
    out = [f"## {SECTION[exp]}. {TITLES[exp]}", ""]
    s = _summary(cfg, exp)
    if not s or not s.get("complete"):
        return out + _not_ready(cfg, exp)
    _, alpha = _settings(cfg)
    B = _exp_B(cfg, exp)
    m = _table(cfg, exp, "metrics")
    comp = _table(cfg, exp, "comparisons")
    ctx = _table(cfg, exp, "contexts")
    n = int(s["context_rows"])
    ctx_view = pd.DataFrame(
        {
            "test month": ctx["month"],
            "month starts": ctx["month_start"],
            "context: settle dates": [
                f"{a} to {b}"
                for a, b in zip(ctx["first_settle_date"], ctx["last_settle_date"], strict=True)
            ],
            "from train / val_tune / val_cal / test": [
                f"{r['rows_from_train']:,} / {r['rows_from_val_tune']:,} / "
                f"{r['rows_from_val_cal']:,} / {r['rows_from_test']:,}"
                for _, r in ctx.iterrows()
            ],
            "context fail share": [f"{100 * v:.2f}%" for v in ctx["context_fail_share"]],
            "month's fail share (sample)": [
                f"{100 * v:.2f}%" for v in ctx["test_month_fail_share"]
            ],
        }
    )
    m["setting"] = m["setting"].map(DRIFT_SETTINGS).fillna(m["setting"])
    keys = {"setting": lambda v: DRIFT_ORDER.get(v, 9)}
    out += [
        "A trade's outcome counts as known once its settlement date has passed. Three settings "
        "per test month (the spec's rolling context is a separate, time-respecting setting):",
        "",
        "- **static, full train:** the frozen Phase 4 XGBoost and the Phase 9 headline TabPFN;",
        f"- **static, recent:** the latest {n:,} trades whose outcome was known before the first "
        "test month started, unchanged for every month;",
        f"- **rolling:** the latest {n:,} trades whose outcome was known before each month "
        "started, refreshed monthly (it takes in earlier test months as their outcomes become "
        "known; in the first month it equals static, recent).",
        "",
        "In the recent and rolling settings XGBoost is refitted on exactly TabPFN's context rows "
        "with the Phase 4 settings (no new tuning), so each TabPFN-vs-XGBoost comparison there is "
        "equal data. The contexts have no random draw, so seeds do not apply.",
        "",
        "**Contexts:**",
        "",
        md(ctx_view),
        "**PR-AUC per test month** (95% CI):",
        "",
        md(_grid(m, ["month", "setting"], "model", "pr_auc", ["xgb", "tabpfn"], keys)),
        "**Top-1% capture per test month:**",
        "",
        md(_grid(m, ["month", "setting"], "model", "top1_capture", ["xgb", "tabpfn"], keys)),
        "**Brier (raw scores) per test month:**",
        "",
        md(_grid(m, ["month", "setting"], "model", "brier", ["xgb", "tabpfn"], keys)),
        fig(c.figure_name(exp), "Drift: PR-AUC, top-1% capture and Brier per test month"),
        f"**Paired comparisons** (B = {B:,}; p (Holm): Holm over all {len(comp)} comparisons of "
        "this table, as planned, the primary result; beside it the D-038 grouping, Holm within "
        "each D-038 family; D-039):",
        "",
        md(
            _comparisons(
                comp,
                {"family": "D-038 family", "month": "test month", "data": "data"},
                B,
                alpha,
                names=_drift_name,
            )
        ),
    ]
    return out


# --------------------------------------------------------------------------------------
# 6. context selection
# --------------------------------------------------------------------------------------
def _cs_name(x: str) -> str:
    if x == "full_train":
        return "full_train"
    return x.replace("best_selected", "best selected")


def _context_selection(cfg: Config) -> list[str]:
    exp = "context-selection"
    out = [f"## {SECTION[exp]}. {TITLES[exp]}", ""]
    s = _summary(cfg, exp)
    if not s or not s.get("complete"):
        return out + _not_ready(cfg, exp)
    B, alpha = _settings(cfg)
    st = _table(cfg, exp, "strategies")
    comp = _table(cfg, exp, "comparisons")
    family_order = {"natural": 0, "failure_enriched": 1, "full_train": 3}
    st = st.assign(
        _order=[family_order.get(f, 2) for f in st["family"]],
        _share=st["fail_share"].fillna(0),
    ).sort_values(["_order", "context_rows", "_share"], kind="stable")
    view = pd.DataFrame(
        {
            "context": [_cs_name(v) for v in st["strategy"]],
            "family": st["family"],
            "rows": [f"{int(v):,}" for v in st["context_rows"]],
            "fail share": ["" if pd.isna(v) else f"{100 * v:g}%" for v in st["fail_share"]],
            "seeds": st["seeds"],
            "PR-AUC [95% CI]": [
                fmt_ci(r["pr_auc"], r["pr_auc_lo"], r["pr_auc_hi"]) for _, r in st.iterrows()
            ],
            "top-1% capture [95% CI]": [
                fmt_ci(r["top1_capture"], r["top1_capture_lo"], r["top1_capture_hi"])
                for _, r in st.iterrows()
            ],
            "tokens to score the sample": [
                "" if pd.isna(v) else f"{int(v):,}" for v in st["tokens_to_score_sample"]
            ],
            "API fit + predict, s": [
                "" if pd.isna(f) or pd.isna(p) else f"{f + p:.0f}"
                for f, p in zip(st["fit_seconds"], st["predict_seconds"], strict=True)
            ],
        }
    )
    out += [
        "Can a smaller TabPFN context match the full one at lower cost and latency? Natural "
        "contexts are the learning-curve contexts, enriched ones the failure-rate sweep's plus "
        "the Phase 7 winner's recipe with five new seeds; all were drawn from train rows only. "
        "Enriched scores are prior-corrected back to the train fail rate (no effect on the "
        "ranking). `full_train` is the Phase 9 headline context; the best selected context is "
        "Phase 7's choice on val_tune (its own seed, Phase 9 scores). Nearest-neighbour contexts "
        "were not rerun on test: they scored far below the others on val_tune (D-031). Tokens are "
        "the free quote for scoring the sample with a context of that size; the times are the "
        "measured API fit and predict times (mean over the jobs; the shared jobs score the val_cal "
        "subsample too).",
        "",
        md(view),
        fig(
            c.figure_name(exp),
            "Context selection: PR-AUC vs context rows and vs API cost, with the full-train "
            "context as the reference band",
        ),
        "**Each context - full_train, paired** (practical; Holm over this table):",
        "",
        md(_comparisons(comp, {}, B, alpha, names=_cs_name)),
    ]
    return out


# --------------------------------------------------------------------------------------
# 7. calibration
# --------------------------------------------------------------------------------------
def _calibration(cfg: Config) -> list[str]:
    exp = "calibration"
    out = [f"## {SECTION[exp]}. {TITLES[exp]}", ""]
    s = _summary(cfg, exp)
    if not s or not s.get("complete"):
        return out + _not_ready(cfg, exp)
    B, alpha = _settings(cfg)
    m = _table(cfg, exp, "metrics")
    comp = _table(cfg, exp, "comparisons")
    m["cell"] = [_ci_cell(r) for _, r in m.iterrows()]
    rows = []
    for model in s["models"]:
        part = m[m["model"] == model]
        row = {"model": MODEL.get(model, model), "method (fitted on val_cal)": s["methods"][model]}
        for metric in ("brier", "ece_mass", "pr_auc"):
            for kind in ("raw", "calibrated"):
                cell = part.loc[(part["metric"] == metric) & (part["scores"] == kind), "cell"]
                row[f"{_metric_name9(metric)}, {kind}"] = cell.iloc[0] if len(cell) else ""
        rows.append(row)
    out += [
        "The raw and calibrated scores of the one-time test run on the comparison sample (no new "
        "model, no API call). Each calibrator was chosen and fitted on val_cal in Phase 6 (Platt "
        "or isotonic by out-of-fold Brier).",
        "",
        md(pd.DataFrame(rows)),
        fig(
            c.figure_name(exp),
            "Reliability diagrams on the test comparison sample (15 equal-mass bins), raw and "
            "calibrated",
        ),
        "**Calibrated - raw, paired** (Holm over this table; for Brier and ECE lower is better):",
        "",
        md(
            _comparisons(
                comp.assign(model=[MODEL.get(v, v) for v in comp["model"]]),
                {"model": "model"},
                B,
                alpha,
                names=lambda x: x,
            ).drop(columns=["A - B"])
        ),
    ]
    return out


# --------------------------------------------------------------------------------------
# 8. effort
# --------------------------------------------------------------------------------------
def _effort(cfg: Config) -> list[str]:
    out = ["## 8. Effort and latency (optional in the spec)", ""]
    eff = _table(cfg, "learning-curve", "effort")
    if eff is None:
        return out + _not_ready(cfg, "learning-curve")
    use = eff  # a reused fit or job keeps the time measured when it first ran
    g = (
        use.groupby(["model", "size"])["seconds"]
        .agg(["median", "count"])
        .reset_index()
        .sort_values(["size", "model"])
    )
    view = pd.DataFrame(
        {
            "training rows": [f"{int(v):,}" for v in g["size"]],
            "model": [MODEL.get(v, v) for v in g["model"]],
            "what is timed": [
                {
                    "lr": "C grid on val_tune + fit (local CPU)",
                    "xgb": "TPE search with early stopping on val_tune + fit (local GPU)",
                    "tabpfn": "API fit + predict (upload, cloud inference)",
                }.get(v, v)
                for v in g["model"]
            ],
            "median seconds": [f"{v:,.1f}" for v in g["median"]],
            "runs": g["count"],
        }
    )
    out += [
        "Wall-clock times measured when each learning-curve fit or API job first ran (a rerun "
        "reuses it and keeps that time). They "
        "describe this laptop and the API on the day of the run, not the models in general. "
        "TabPFN needs no tuning, but every prediction sends the context to the cloud API and "
        "costs tokens; XGBoost needs a search once and then scores locally in milliseconds. The "
        "spec's optional per-segment tuning comparison was not run.",
        "",
        md(view),
    ]
    return out


# --------------------------------------------------------------------------------------
# 9. draft guideline
# --------------------------------------------------------------------------------------
def _rec(sign: int) -> str:
    return "TabPFN" if sign > 0 else "XGBoost" if sign < 0 else "either (no significant gap)"


def guideline_rows(cfg: Config) -> pd.DataFrame:
    """The draft guideline: one row per condition, from the finished experiments only."""
    B, alpha = _settings(cfg)
    rows = []
    comp = _table(cfg, "learning-curve", "comparisons") if _done(cfg, "learning-curve") else None
    if comp is not None:
        part = comp[
            (comp["model_a"] == "tabpfn")
            & (comp["model_b"] == "xgb")
            & (comp["metric"] == "pr_auc")
        ]
        for _, r in part.sort_values("size").iterrows():
            rows.append(
                {
                    "condition": f"training data of about {int(r['size']):,} rows",
                    "evidence (TabPFN - XGBoost)": f"PR-AUC {_diff(r)}, p (Holm) "
                    f"{_p(r['p_holm'], _exp_B(cfg, 'learning-curve'))}",
                    "draft recommendation": _rec(_sign(r, alpha)),
                    "see": f"section {SECTION['learning-curve']}",
                }
            )
    comp = _table(cfg, "failure-rate", "comparisons") if _done(cfg, "failure-rate") else None
    if comp is not None:
        comp = comp.assign(m_order=(comp["metric"] != "pr_auc").astype(int))
        for _, r in comp.sort_values(["fail_share", "m_order"]).iterrows():
            what = "PR-AUC" if r["metric"] == "pr_auc" else "Brier after prior correction"
            rows.append(
                {
                    "condition": f"training fail share {100 * r['fail_share']:g}%",
                    "evidence (TabPFN - XGBoost)": f"{what} {_diff(r)}, p (Holm) "
                    f"{_p(r['p_holm'], _exp_B(cfg, 'failure-rate'))}",
                    "draft recommendation": _rec(_sign(r, alpha)),
                    "see": f"section {SECTION['failure-rate']}",
                }
            )
    comp = _table(cfg, "cold-start", "comparisons") if _done(cfg, "cold-start") else None
    if comp is not None:
        signs = comp.assign(sign=[_sign(r, alpha) for _, r in comp.iterrows()])
        for a, part in signs.groupby("rows_added", sort=True):
            t, x = int((part["sign"] > 0).sum()), int((part["sign"] < 0).sum())
            rows.append(
                {
                    "condition": f"cold start: {a} rows of an unseen asset class",
                    "evidence (TabPFN - XGBoost)": f"PR-AUC: TabPFN better in {t}, XGBoost "
                    f"better in {x}, no significant gap in {len(part) - t - x} of {len(part)} "
                    "classes",
                    "draft recommendation": _rec(1 if t > x else -1 if x > t else 0),
                    "see": f"section {SECTION['cold-start']}",
                }
            )
    comp = _table(cfg, "drift", "comparisons") if _done(cfg, "drift") else None
    if comp is not None:
        pr = comp[comp["metric"] == "pr_auc"]
        # (A, B, condition, recommendation if A better, if B better, if neither)
        drift_rows = (
            ("tabpfn@rolling", "xgb@rolling", "rolling context, equal data: TabPFN - XGBoost",
             "TabPFN", "XGBoost", "either (no significant gap)"),
            ("tabpfn@rolling", "tabpfn@static_recent", "TabPFN: rolling - static recent context",
             "refresh monthly", "a static context is enough", "no significant gain from refreshing"),
            ("xgb@rolling", "xgb@static_recent", "XGBoost: monthly refit - static recent fit",
             "refit monthly", "a static fit is enough", "no significant gain from refitting"),
            ("tabpfn@rolling", "tabpfn@static_full", "TabPFN: rolling recent context - full train",
             "a recent context beats the full one", "keep the full-train context",
             "no significant difference"),
            ("xgb@rolling", "xgb@static_full", "XGBoost: monthly refit on recent - full train",
             "refit on recent data", "keep the full-train model", "no significant difference"),
        )  # fmt: skip
        for a, b, label, if_a, if_b, neither in drift_rows:
            part = pr[(pr["model_a"] == a) & (pr["model_b"] == b)]
            if part.empty:
                continue
            signs = [_sign(r, alpha) for _, r in part.iterrows()]
            diffs = ", ".join(
                f"month {int(r['month'])} {r['diff']:+.4f}" for _, r in part.iterrows()
            )
            wins_a, wins_b = sum(v > 0 for v in signs), sum(v < 0 for v in signs)
            rows.append(
                {
                    "condition": f"drift ({label})",
                    "evidence (TabPFN - XGBoost)": f"PR-AUC A - B: {diffs}; A significantly "
                    f"better (Holm) in {wins_a}, B in {wins_b} of {len(signs)} months",
                    "draft recommendation": (
                        if_a if wins_a > wins_b else if_b if wins_b > wins_a else neither
                    ),
                    "see": f"section {SECTION['drift']}",
                }
            )
    st = _table(cfg, "context-selection", "strategies") if _done(cfg, "context-selection") else None
    comp = _table(cfg, "context-selection", "comparisons") if st is not None else None
    if comp is not None:
        pr = comp[comp["metric"] == "pr_auc"].merge(
            st[["strategy", "context_rows", "tokens_to_score_sample"]], on="strategy", how="left"
        )
        ok = pr[[_sign(r, alpha) >= 0 for _, r in pr.iterrows()]].sort_values("context_rows")
        full = st[st["strategy"] == "full_train"]
        full_tokens = full["tokens_to_score_sample"].iloc[0] if len(full) else np.nan
        if len(ok):
            r = ok.iloc[0]
            text = (
                f"smallest context not significantly worse than full_train: {r['strategy']} "
                f"({int(r['context_rows']):,} rows; PR-AUC {_diff(r)} vs full_train; "
                f"{_num(r['tokens_to_score_sample'])} vs {_num(full_tokens)} tokens to score "
                "the sample)"
            )
        else:
            text = "every smaller context was significantly worse than full_train"
        rows.append(
            {
                "condition": "TabPFN context size and API cost",
                "evidence (TabPFN - XGBoost)": text,
                "draft recommendation": "use the smallest context that is not worse",
                "see": f"section {SECTION['context-selection']}",
            }
        )
    comp = _table(cfg, "calibration", "comparisons") if _done(cfg, "calibration") else None
    if comp is not None:
        br = comp[comp["metric"] == "brier"]
        parts = [
            f"{MODEL.get(r['model'], r['model'])} ({r['method']}) {r['diff']:+.5f}"
            for _, r in br.iterrows()
        ]
        helps = [MODEL.get(r["model"], r["model"]) for _, r in br.iterrows() if _sign(r, alpha) > 0]
        hurts = [MODEL.get(r["model"], r["model"]) for _, r in br.iterrows() if _sign(r, alpha) < 0]
        rec = "; ".join(
            t
            for t in (
                f"calibrate: {', '.join(helps)}" if helps else "",
                f"raw scores already better calibrated on test: {', '.join(hurts)}"
                if hurts
                else "",
            )
            if t
        )
        rows.append(
            {
                "condition": "probabilities used as probabilities (not only for ranking)",
                "evidence (TabPFN - XGBoost)": "Brier calibrated - raw: " + "; ".join(parts),
                "draft recommendation": rec or "calibration makes no significant difference",
                "see": f"section {SECTION['calibration']}",
            }
        )
    rows += [
        {
            "condition": "latency and running cost",
            "evidence (TabPFN - XGBoost)": "section 8 (measured times) and the token columns of "
            f"section {SECTION['context-selection']}",
            "draft recommendation": "[STUDENT: weigh the API round trip and token cost against "
            "XGBoost's local scoring for the intended use]",
            "see": "section 8",
        },
        {
            "condition": "licence, data residency and deployment",
            "evidence (TabPFN - XGBoost)": "[STUDENT: fill in from the Prior Labs terms of use "
            "and the TabPFN-4 licence, and from your organisation's rules on sending data to a "
            "cloud API; XGBoost is open source (Apache-2.0) and runs locally]",
            "draft recommendation": "[STUDENT]",
            "see": "external sources",
        },
    ]
    return pd.DataFrame(rows)


def _guideline(cfg: Config) -> list[str]:
    _, alpha = _settings(cfg)
    rows = guideline_rows(cfg)
    return [
        "## 9. Draft TabPFN-vs-XGBoost guideline",
        "",
        "> **DRAFT for the student to review and rewrite.** The recommendations below are "
        "generated by a fixed rule from the comparisons above: *TabPFN* or *XGBoost* when the "
        "Holm-adjusted difference is significant at "
        f"{alpha:g} and its 95% CI excludes zero, otherwise *either*. They hold for this "
        "synthetic dataset, this evaluation sample and these budgets; they are not general "
        "claims. Items in [brackets] need the student's own sources.",
        "",
        md(rows),
    ]


def _done(cfg: Config, exp: str) -> bool:
    s = _summary(cfg, exp)
    return bool(s and s.get("complete"))


def _num(v) -> str:
    return "?" if v is None or pd.isna(v) else f"{int(v):,}"


# --------------------------------------------------------------------------------------
# the report
# --------------------------------------------------------------------------------------
def build_study_report(cfg: Config) -> Path:
    intro = (
        "Supporting study for objective O2 (deliverable D4): when is the pretrained TabPFN "
        "better than tuned XGBoost for settlement-fail prediction, and at what cost? Every "
        "experiment runs after the one-time test evaluation and scores the same test rows as the "
        "Phase 9 comparison; nothing is tuned or selected on test."
    )
    parts = [header(cfg, "TabPFN vs XGBoost study (Phase 10)", "experiment all", intro)]
    parts += _setup(cfg)
    parts += _learning_curve(cfg)
    parts += _failure_rate(cfg)
    parts += _cold_start(cfg)
    parts += _drift(cfg)
    parts += _context_selection(cfg)
    parts += _calibration(cfg)
    parts += _effort(cfg)
    parts += _guideline(cfg)
    return write_text(report_path(cfg), "\n".join(parts) + "\n")
