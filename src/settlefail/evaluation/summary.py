"""``reports/stage1_summary.md`` (Phase 11): the Stage 1 summary for the dissertation, a DRAFT.

Rendered only from saved artifacts: the Phase 9 test tables and summary, the Phase 10 study
(through its guideline rows), the other reports' figure references and ``docs/decisions.md``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from settlefail.config import Config
from settlefail.evaluation import phase9
from settlefail.evaluation.report import _p, header, md
from settlefail.utils.io import fmt_ci, read_json, save_table, write_text

NAMES = {
    "no_skill": "No-skill (constant train fail rate)",
    "lr": "Logistic regression",
    "xgb": "XGBoost",
    "tabpfn": "TabPFN, full_train context",
    "tabpfn_best": "TabPFN, best selected context",
    "routed": "Routed (XGBoost or TabPFN per segment)",
}
HEADLINE_MODELS = ("no_skill", "lr", "xgb", "tabpfn", "tabpfn_best", "routed")
RULE = "f1_max"  # the fixed threshold shown in the headline table (others: 03, section 7)


def summary_path(cfg: Config) -> Path:
    return cfg.reports_dir / "stage1_summary.md"


def _t(cfg: Config, name: str) -> pd.DataFrame:
    return pd.read_csv(cfg.tables_dir / f"{name}.csv")


def _cell(m: pd.DataFrame, model: str, metric: str) -> str:
    row = m[(m["model"] == model) & (m["metric"] == metric)]
    if row.empty:
        return ""
    r = row.iloc[0]
    return fmt_ci(float(r["estimate"]), float(r["lo"]), float(r["hi"]))


def _thr_cell(t: pd.DataFrame, model: str, what: str) -> str:
    row = t[(t["model"] == model) & (t["rule"] == RULE)]
    if row.empty or pd.isna(row.iloc[0][what]):
        return "n/a" if not row.empty else ""
    r = row.iloc[0]
    return fmt_ci(float(r[what]), float(r[f"{what}_lo"]), float(r[f"{what}_hi"]))


def headline_table(cfg: Config) -> pd.DataFrame:
    """Every model on the test comparison sample: calibrated scores (the deployed ones), plus the
    raw-score PR-AUC of the Phase 9 ranking comparison."""
    m = _t(cfg, "final_test_sample_metrics")
    t = _t(cfg, "final_test_sample_thresholds")
    rows = []
    for model in HEADLINE_MODELS:
        cal = model if model in ("no_skill", "routed") else f"{model}_cal"
        raw = model if model != "routed" else None
        rows.append(
            {
                "model": NAMES[model],
                "PR-AUC (raw scores)": _cell(m, raw, "pr_auc") if raw else "",
                "PR-AUC": _cell(m, cal, "pr_auc"),
                "top-1% capture": _cell(m, cal, "top1_capture"),
                "top-1% precision": _cell(m, cal, "top1_precision"),
                "precision": _thr_cell(t, cal, "precision"),
                "recall": _thr_cell(t, cal, "recall"),
                "F1": _thr_cell(t, cal, "f1"),
                "accuracy": _thr_cell(t, cal, "accuracy"),
                "Brier": _cell(m, cal, "brier"),
            }
        )
    return pd.DataFrame(rows)


def _finding(comp: pd.DataFrame, family: str, a: str, b: str, metric: str, B: int, alpha: float):
    row = comp[
        (comp["family"] == family)
        & (comp["model_a"] == a)
        & (comp["model_b"] == b)
        & (comp["metric"] == metric)
        & (comp["test"] == "paired bootstrap")
    ]
    if row.empty:
        return None
    r = row.iloc[0]
    lower_better = metric in ("brier", "ece_mass", "ece_width")
    sig = r["p_holm"] < alpha and (r["lo"] > 0 or r["hi"] < 0)
    if not sig:
        verdict = "no significant difference"
    else:
        a_better = (r["diff"] < 0) if lower_better else (r["diff"] > 0)
        verdict = f"{_name(a) if a_better else _name(b)} better"
    return (
        f"{_name(a)} - {_name(b)}, {_metric(metric)}: {r['diff']:+.4f} "
        f"[{r['lo']:+.4f}, {r['hi']:+.4f}], Holm-adjusted p {_p(r['p_holm'], B, eq=True)}: "
        f"{verdict}."
    )


def _name(model: str) -> str:
    base = model.removesuffix("_cal")
    return NAMES.get(base, base) + (" (calibrated)" if model.endswith("_cal") else "")


def _metric(metric: str) -> str:
    return {
        "pr_auc": "PR-AUC",
        "brier": "Brier",
        "f1_max:f1": "F1 at the val_cal F1-max threshold",
        "top1_capture": "top-1% capture",
    }.get(metric, metric)


def _o1(cfg: Config, B: int, alpha: float) -> list[str]:
    comp = _t(cfg, "final_test_sample_comparisons")
    full = _t(cfg, "final_test_full_comparisons")
    full["family"] = full["family"].fillna("")
    checks = [
        (comp, "ranking, raw scores", "tabpfn", "xgb", "pr_auc"),
        (comp, "ranking, raw scores", "tabpfn_best", "xgb", "pr_auc"),
        (comp, "ranking, raw scores", "xgb", "lr", "pr_auc"),
        (comp, "probabilities, calibrated scores", "tabpfn_cal", "xgb_cal", "brier"),
        (comp, "fixed thresholds, calibrated scores", "tabpfn_cal", "xgb_cal", "f1_max:f1"),
        (comp, "routing, calibrated scores", "routed", "xgb_cal", "pr_auc"),
    ]
    lines = [_finding(df, *k, B, alpha) for df, *k in checks]
    out = [f"- On the {_sample_text(cfg)}: " + s for s in lines if s]
    f = _finding(full, "ranking, raw scores", "xgb", "lr", "pr_auc", B, alpha)
    if f:
        out.append("- On all test trades: " + f)
    r = _t(cfg, "final_test_reason_metrics")
    mf = r[r["metric"] == "macro_f1"].set_index("model")
    if {"xgb", "lr", "prior"} <= set(mf.index):
        out.append(
            "- Reason model on the failed test trades, macro-F1: XGBoost "
            f"{fmt_ci(*mf.loc['xgb', ['estimate', 'lo', 'hi']])}, logistic regression "
            f"{fmt_ci(*mf.loc['lr', ['estimate', 'lo', 'hi']])}, class prior "
            f"{fmt_ci(*mf.loc['prior', ['estimate', 'lo', 'hi']])}."
        )
    return out


def _sample_text(cfg: Config) -> str:
    s = read_json(phase9.summary_path(cfg, "test"))["sample"]
    return f"comparison sample ({s['rows']:,} test trades)"


def _figure_index(cfg: Config) -> pd.DataFrame:
    rows = []
    for path in sorted(cfg.reports_dir.glob("0*.md")):
        text = path.read_text(encoding="utf-8")
        for alt, name in re.findall(r"!\[([^\]]*)\]\(figures/([^)]+)\.png\)", text):
            rows.append({"figure": f"`figures/{name}.png`", "report": path.name, "caption": alt})
    return pd.DataFrame(rows).drop_duplicates("figure")


TABLE_GROUPS = {
    "audit_": "data audit (Phase 2)",
    "eda_": "exploratory analysis (Phase 3)",
    "baselines_": "baselines on validation (Phase 4)",
    "reason_": "reason model on validation (Phase 5)",
    "calibration_": "calibration and thresholds (Phase 6)",
    "explain_": "SHAP explanations (Phase 6)",
    "tabpfn_": "TabPFN on validation (Phase 7)",
    "routing_": "segment routing (Phase 8)",
    "evaluate_": "harness dry run on val_cal (Phase 9)",
    "final_test_": "one-time test evaluation (Phase 9)",
    "study_": "TabPFN vs XGBoost study (Phase 10)",
}
SUGGESTED_TABLES = {
    "final_test_sample_metrics": "Every model on the test comparison sample, with 95% CIs",
    "final_test_sample_comparisons": "Paired model comparisons on test, Holm-adjusted",
    "final_test_full_metrics": "Logistic regression, XGBoost and the routed model on all test "
    "trades",
    "final_test_reason_metrics": "Reason model on the failed test trades",
    "study_learning_curve_metrics": "Learning curve: metrics vs training rows",
    "study_cold_start_comparisons": "Cold start: TabPFN - XGBoost per held-out asset class",
    "study_drift_metrics": "Drift: metrics per test month and setting",
    "study_context_selection_strategies": "TabPFN context strategies vs full_train, with cost",
}


def _table_index(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    names = sorted(p.stem for p in cfg.tables_dir.glob("*.csv"))
    groups = []
    for prefix, what in TABLE_GROUPS.items():
        n = sum(name.startswith(prefix) for name in names)
        if n:
            groups.append({"files": f"`tables/{prefix}*`", "content": what, "tables": n})
    suggested = pd.DataFrame(
        [
            {"table": f"`tables/{name}.csv`", "suggested caption": caption}
            for name, caption in SUGGESTED_TABLES.items()
            if name in names
        ]
    )
    return pd.DataFrame(groups), suggested


def _decisions(cfg: Config) -> pd.DataFrame:
    path = cfg.root / "docs" / "decisions.md"
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^### (D-\d+) · ([\d-]+) · ([^·]+) · (.+)$", line)
            if m:
                rows.append({"id": m[1], "phase": m[3].strip(), "decision": m[4].strip()})
    return pd.DataFrame(rows)


RUNTIME_EXCLUDED = ("report",)  # its own runs would change this table at every rebuild


def runtime_table(cfg: Config) -> pd.DataFrame:
    """Wall-clock time per command, from the run manifests of this mode (``report`` excluded,
    so that rebuilding the reports leaves them unchanged)."""
    runs = cfg.outputs_dir / "runs"
    rows: dict[str, dict] = {}
    for d in sorted(runs.iterdir()) if runs.exists() else []:
        path = d / "manifest.json"
        if not path.exists():
            continue
        m = read_json(path)
        if m.get("mode") != cfg.mode or m.get("duration_s") is None:
            continue
        if m.get("command") in RUNTIME_EXCLUDED:
            continue
        r = rows.setdefault(m["command"], {"command": m["command"], "runs": 0, "ok": 0, "s": []})
        r["runs"] += 1
        r["ok"] += m.get("status") == "ok"
        r["s"].append(float(m["duration_s"]))
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(
        {
            "command": [r["command"] for r in rows.values()],
            "runs (successful)": [f"{r['runs']} ({r['ok']})" for r in rows.values()],
            "longest run, min": [f"{max(r['s']) / 60:.1f}" for r in rows.values()],
            "all runs, min": [f"{sum(r['s']) / 60:.1f}" for r in rows.values()],
        }
    )


def build_summary_report(cfg: Config) -> Path:
    ev = cfg["evaluation"]
    B, alpha = int(ev["bootstrap_B"]), float(ev["alpha"])
    t = read_json(phase9.summary_path(cfg, "test"))
    from settlefail.models.tabpfn import full_split_rows

    try:
        sizes = full_split_rows(cfg)
    except Exception:  # noqa: BLE001 - the sizes are context only
        sizes = {}
    split_text = ", ".join(f"{s} {n:,}" for s, n in sizes.items())
    out = [
        header(cfg, "Stage 1 summary (draft)", "report"),
        "> **DRAFT: a starting point for the student's own writing.** Every number below is "
        "generated from saved artifacts; the wording around them is a suggestion to rewrite.",
        "",
        "## 1. What Stage 1 did",
        "",
        "Stage 1 predicts, for each settlement trade, the probability that it fails, P(fail), and "
        "the probability of each fail reason given a fail, P(reason | fail), with explanations. "
        "It compares logistic regression, tuned XGBoost and the pretrained TabPFN (Prior Labs "
        "API), and routes segments between XGBoost and TabPFN. Data: the public synthetic "
        f"dataset, split by time ({split_text or 'see 01_data_audit.md'} trades). Hyperparameters "
        "come from val_tune; calibration, routing and thresholds from val_cal; the test months "
        "were evaluated once, after the `stage1-freeze` tag.",
        "",
        "## 2. Headline comparison on test",
        "",
        f"The {_sample_text(cfg)}, {t['sample']['fails']:,} fails; the same fraction of trades "
        f"from each of its {t['sample']['days']} settlement days, so that TabPFN could score it "
        "within the API budget (D-033). Calibrated scores (the probabilities Stage 2 receives); "
        "precision, recall, F1 and accuracy at the val_cal F1-max threshold, applied unchanged; "
        "the raw-score PR-AUC is the one of the Phase 9 ranking comparison (isotonic calibration "
        "creates ties that can lower PR-AUC). 95% CIs from the day-blocked, month-stratified "
        f"bootstrap (B = {B}). Other thresholds, the full test set, months and segments: "
        "`03_stage1_results.md`, section 7.",
        "",
        md(headline_table(cfg)),
        "## 3. Findings per objective",
        "",
        "### O1: predicting settlement fails (generated from the Phase 9 tables)",
        "",
        *_o1(cfg, B, alpha),
        "",
        "### O2: when is the pretrained model worth it? (generated from the Phase 10 study)",
        "",
    ]
    study = cfg.outputs_dir / "study"
    if study.exists():
        from settlefail.experiments.report import guideline_rows

        out += [
            "The draft guideline of `06_tabpfn_study.md`, section 9 (a fixed rule over the "
            "Holm-adjusted comparisons; the student reviews and rewrites it):",
            "",
            md(guideline_rows(cfg).assign(see=lambda d: "06, " + d["see"])),
        ]
    else:
        out += ["*The Phase 10 study has not been run yet (`experiment all`).*", ""]
    dec = _decisions(cfg)
    out += [
        "## 4. Limitations and threats to validity (draft)",
        "",
        "- **Synthetic data.** The dataset is generated, so the results describe the generator's "
        "world; real settlement data may have other patterns, noise and fail rates.",
        "- **Generator circularity.** The labels were produced by a generator from the same kind "
        "of trade attributes the models see, so a model may partly learn the generator's own "
        "rules back; how well that carries over to real settlement data is unknown. The "
        "generator's code and the `truth/` folder were never read (rule 2), and the Stage 2 "
        "evidence rules are to be written from domain knowledge, but the circularity remains.",
        "- **No days-late information.** The label says whether a trade failed and why, not how "
        "late it settled, so costs of a fail cannot be weighted by its length.",
        "- **TabPFN-4 is cloud-only.** It runs only through the Prior Labs API; its published "
        "figures were self-reported by its makers when this study ran; scores depend on the "
        "API version on the day (recorded with every job); the budget limited seeds and context "
        "sizes (D-035).",
        "- **Comparison sample.** TabPFN was scored on a uniform sample of test (stratified by "
        "settlement day), not on every test trade; LR, XGBoost and the routed model were also "
        "evaluated on all test trades.",
        "- **One test period.** Four test months; month-to-month variation is large (see the "
        "per-month tables), so other periods could rank the models differently.",
        "- **Assumptions and judgement calls**, each recorded in `docs/decisions.md` "
        f"({len(dec)} entries):",
        "",
        md(dec) if len(dec) else "",
        "## 5. Index of figures and tables",
        "",
        "Captions are the figure titles used in the reports; shorten them for the dissertation.",
        "",
        md(_figure_index(cfg)),
    ]
    groups, suggested = _table_index(cfg)
    out += [
        "**Tables** (CSV with full precision for p-values, and markdown) by stage:",
        "",
        md(groups),
        "**Suggested tables for the dissertation:**",
        "",
        md(suggested) if len(suggested) else "",
    ]
    rt = runtime_table(cfg)
    if len(rt):
        save_table(rt, "runtimes", cfg.tables_dir)
    out += [
        "## 6. Reproduction: runtimes and hardware",
        "",
        "One command rebuilds Stage 1 up to the reports: `python -m settlefail.cli all --config "
        "configs/full.yaml` (then, once, `evaluate --final`, and `experiment all` for the "
        "study). Wall-clock times of the runs on the build laptop (hardware in "
        "`environment.md`), from the run manifests in `outputs/runs/`. Some runs reused cached "
        "TabPFN jobs and fits, and some were stopped (daily API limit, checkpoints) and resumed, "
        "so the longest run is the closest to a cold start and the total is the time spent. "
        "The `report` command itself is not listed (its own runs would change this table at "
        "every rebuild):",
        "",
        md(rt) if len(rt) else "*No run manifests found.*\n",
    ]
    return write_text(summary_path(cfg), "\n".join(out) + "\n")
