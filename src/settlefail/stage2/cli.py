"""Stage 2 commands, registered on the main CLI (``python -m settlefail.cli <command>``).

Commands (spec section 6): ``stage2-check``, ``stage2-docs``, ``stage2-prereg``,
``stage2-rules``, ``stage2-engine``, ``stage2-baselines``, ``stage2-simulate``,
``stage2-preliminary``, ``midterm-report`` and ``stage2-midterm``. While ``stage2.scope`` is
``midterm``, every ``--period`` option accepts ``s2_tune`` only.

Exit codes: 1 a check failed (checkpoint 1), 2 missing inputs, 3 scope or pre-registration
refusal, 4 unpinned full-mode run.
"""

from __future__ import annotations

import logging
from typing import Annotated

import typer

from settlefail.config import DEFAULT_CONFIG, Config

log = logging.getLogger("settlefail.stage2")

ConfigOpt = Annotated[
    str, typer.Option("--config", "-c", help="YAML config: configs/dev.yaml or configs/full.yaml.")
]
PeriodOpt = Annotated[
    str, typer.Option("--period", help="Stage 2 period; s2_tune only while scope is midterm.")
]


def _init(config: str) -> Config:
    from settlefail.stage2.config import load_stage2_config
    from settlefail.utils.logging import setup_logging

    setup_logging()
    cfg = load_stage2_config(config)
    log.info(
        "Stage 2 config %s (mode=%s, scope=%s, hash=%s)",
        cfg.source.name if cfg.source else "?",
        cfg.mode,
        cfg["stage2"]["scope"],
        cfg.hash(),
    )
    return cfg


def _not_ready(phase: str) -> None:
    log.error("This command belongs to Stage 2 %s and is not implemented yet.", phase)
    raise typer.Exit(code=2)


def _guard_period(cfg: Config, period: str) -> None:
    from settlefail.stage2 import io

    try:
        io.check_cli_period(cfg, period)
    except io.ScopeError as exc:
        log.error("%s", exc)
        raise typer.Exit(code=3) from exc


def stage2_check(config: ConfigOpt = DEFAULT_CONFIG) -> None:
    """Phase 0: Stage 1 state, contract validation for Stage 2, stage1_inputs.json."""
    cfg = _init(config)
    from settlefail.stage2 import io
    from settlefail.stage2.runs import prereg_status, stage2_run
    from settlefail.utils.io import save_table, write_json

    structural = prereg_status(cfg)["tag"] is None  # the Phase 0 exception is used once (D-058)
    table, extra = io.input_check(cfg, structural_labels=structural)
    failed = table[table["status"] == "FAIL"]
    for r in table.itertuples(index=False):
        log.info("%-5s %-50s %-8s %s", r.status, r.check, r.split, r.value)
    if not failed.empty:
        save_table(table, "stage2_input_check", cfg.tables_dir)
        log.error(
            "Checkpoint 1: %d check(s) failed: %s. Stop and ask the student.",
            len(failed),
            "; ".join(f"{r.check} ({r.split}): {r.detail}" for r in failed.itertuples()),
        )
        raise typer.Exit(code=1)
    if not io.stage1_inputs_path(cfg).exists():
        io.write_stage1_inputs(cfg)
        log.info("Wrote %s", io.stage1_inputs_path(cfg))
    with stage2_run(cfg, "stage2-check") as run:
        rec = io.verify_stage1_inputs(cfg)
        csv, md = save_table(table, "stage2_input_check", cfg.tables_dir)
        summary = write_json(
            {**extra, "stage1_inputs": rec["files"], "checks": len(table)},
            io.out_dir(cfg) / "stage2_check.json",
        )
        run.add_inputs(cfg.root / "reports" / "tables" / "split_summary.csv")
        run.add_outputs(csv, md, summary, io.stage1_inputs_path(cfg))
        run.log_metrics(
            checks=len(table),
            failed=0,
            s2_tune_rows=extra["s2_tune"]["rows"],
            s2_tune_fail_rate=extra["s2_tune"]["fail_rate"],
            flagged_threshold=extra["flagged_threshold"]["threshold"],
        )
    log.info(
        "stage2-check passed: %d checks, Stage 1 is frozen and the contract is valid.", len(table)
    )


def _preflight(cfg: Config, verify_contract: bool = True) -> None:
    """The checks of ``stage2_run`` up front, with the refusals turned into exit codes."""
    from settlefail.stage2 import io
    from settlefail.stage2.runs import UnpinnedRun, preflight

    try:
        preflight(cfg, verify_contract)
    except UnpinnedRun as exc:
        log.error("%s", exc)
        raise typer.Exit(code=4) from exc
    except io.ContractChanged as exc:
        log.error("%s", exc)
        raise typer.Exit(code=1) from exc


def _docs(cfg: Config, run) -> list:
    from settlefail.stage2 import docs, io

    written = [docs.write_assumptions(cfg)]
    written.append(docs.write_decision_table(cfg, io.high_value_limit(cfg)))
    run.add_inputs(cfg.root / "configs" / "stage2.yaml", io.features_file(cfg, "train"))
    run.add_outputs(*written)
    for p in written:
        log.info("Wrote %s", p)
    return written


def stage2_docs(config: ConfigOpt = DEFAULT_CONFIG) -> None:
    """Generate docs/stage2_assumptions.md and docs/stage2_decision_table.md from the config and
    the code (dev mode writes to outputs/dev/stage2/)."""
    cfg = _init(config)
    from settlefail.stage2.runs import stage2_run

    _preflight(cfg, verify_contract=False)
    with stage2_run(cfg, "stage2-docs", verify_contract=False) as run:
        _docs(cfg, run)


def _prereg_facts(cfg: Config) -> dict:
    """Published Stage 1 facts quoted by the pre-registration (read from Stage 1 tables)."""
    import pandas as pd

    t = cfg.root / "reports" / "tables"
    split = pd.read_csv(t / "split_summary.csv").set_index("split")
    shares = [float(split.loc["train", f"share_{r}"]) for r in cfg["targets"]["reason_classes"]]
    audit = pd.read_csv(t / "audit_missing_vs_fail.csv").set_index("feature")
    row = audit.loc["hours_to_confirmation"]
    keys = ("fail_rate_null", "fail_rate_not_null", "difference", "diff_lo", "diff_hi", "p")
    return {
        "base_share_min": min(shares),
        "base_share_max": max(shares),
        "audit_null": {k: float(row[k]) for k in keys},
    }


def stage2_prereg(
    config: ConfigOpt = DEFAULT_CONFIG,
    draft: Annotated[
        bool,
        typer.Option(
            "--draft",
            help="Write the checkpoint-2 draft to outputs/stage2/ (nothing is pre-registered).",
        ),
    ] = False,
) -> None:
    """Phase 2: the pre-registration document (label-free). With --draft: the version shown to
    the student at checkpoint 2; without: docs/stage2_preregistration.md, written only after the
    student's explicit OK, then committed and tagged stage2-prereg."""
    cfg = _init(config)
    from settlefail.stage2 import docs, io
    from settlefail.stage2 import rules as R
    from settlefail.stage2.runs import prereg_status, stage2_run
    from settlefail.utils.io import save_table

    if not draft and cfg.mode == "full" and prereg_status(cfg)["tag"] is not None:
        log.error("The stage2-prereg tag exists: the pre-registration is fixed (spec rule 5).")
        raise typer.Exit(code=3)
    _preflight(cfg, verify_contract=False)
    with stage2_run(cfg, "stage2-prereg-draft" if draft else "stage2-prereg") as run:
        train = io.load_period(cfg, "train")  # features only: no label is read
        check = R.data_check(R.evidence_rules(cfg), train, cfg)
        extra = {
            "high_value_limit": io.high_value_limit(cfg),
            "flagged_threshold": io.flagged_threshold(cfg)["threshold"],
            **_prereg_facts(cfg),
        }
        if not draft:
            from datetime import date

            extra["approved"] = date.today().isoformat()
        tables = save_table(check, "stage2_rules_data_check", cfg.tables_dir)
        path = docs.write_preregistration(cfg, check, extra, draft=draft)
        run.add_inputs(io.features_file(cfg, "train"), cfg.root / cfg["stage2"]["rules_file"])
        run.add_outputs(path, *tables)
        run.log_metrics(draft=draft, high_value_limit=extra["high_value_limit"],
                        thresholds=check.attrs.get("thresholds", {}))  # fmt: skip
    log.info("Wrote %s", path)


DeviationOpt = Annotated[
    str | None,
    typer.Option(
        "--deviation",
        help="Id of a logged deviation (docs/decisions.md) when a pre-registered file changed.",
    ),
]


def _require_prereg(cfg: Config, deviation: str | None) -> dict:
    from settlefail.stage2.runs import PreregError, require_prereg

    try:
        return require_prereg(cfg, deviation)
    except PreregError as exc:
        log.error("%s", exc)
        raise typer.Exit(code=3) from exc


def stage2_rules(config: ConfigOpt = DEFAULT_CONFIG, deviation: DeviationOpt = None) -> None:
    """Phase 2: validate the evidence rules on train (after stage2-prereg), check stability on
    val_tune, save outputs/stage2/rules_kept.json and write reports/07_evidence_rules.md."""
    cfg = _init(config)
    from settlefail.stage2 import io, report, rule_validation
    from settlefail.stage2 import rules as R
    from settlefail.stage2.runs import stage2_run
    from settlefail.utils.io import save_table

    prereg = _require_prereg(cfg, deviation)
    _preflight(cfg)
    with stage2_run(cfg, "stage2-rules") as run:
        res = rule_validation.run_validation(cfg, prereg)
        saved = []
        for key, name, index in (
            ("train", "stage2_rules_train", False),
            ("val_tune", "stage2_rules_val_tune", False),
            ("cofire", "stage2_rules_cofire", True),
            ("cause_cofire", "stage2_rules_cause_cofire", True),
            ("coverage_train", "stage2_rules_coverage_train", False),
            ("coverage_val_tune", "stage2_rules_coverage_val_tune", False),
        ):
            saved += save_table(res[key], name, cfg.tables_dir, index=index)
        keep = res["record"]["keep_criteria"]
        saved += report.rule_figures(cfg, res["train"], res["cofire"], keep)
        path = report.build_evidence_report(cfg)
        run.add_inputs(
            io.features_file(cfg, "train"),
            io.features_file(cfg, "val_tune"),
            cfg.root / cfg["stage2"]["rules_file"],
        )
        run.add_outputs(R.kept_path(cfg), path, *saved)
        run.log_metrics(
            prereg_commit=prereg.get("tag"),
            deviation=prereg.get("deviation"),
            kept=[r["id"] for r in res["record"]["kept"]],
            dropped=res["record"]["dropped"],
            thresholds=res["record"]["thresholds"],
        )
    log.info("Wrote %s and %s", R.kept_path(cfg), path)


def stage2_engine(
    config: ConfigOpt = DEFAULT_CONFIG,
    period: PeriodOpt = "s2_tune",
    variant: Annotated[str, typer.Option("--variant", help="full or an ablation A1-A6.")] = "full",
) -> None:
    """Phase 3: run components 1-5 on a period (no labels) and write the decisions."""
    cfg = _init(config)
    _guard_period(cfg, period)
    import time

    from settlefail.stage2 import io
    from settlefail.stage2 import rules as R
    from settlefail.stage2.decision import VARIANTS
    from settlefail.stage2.engine import EngineContext, engine_dir, engine_summary, run_engine
    from settlefail.stage2.runs import stage2_run
    from settlefail.utils.io import ensure_dir, save_table

    if variant not in VARIANTS:
        log.error("Unknown variant %r (choose from %s)", variant, ", ".join(VARIANTS))
        raise typer.Exit(code=2)
    if not R.kept_path(cfg).exists():
        log.error("%s is missing: run stage2-rules first (Phase 2).", R.kept_path(cfg))
        raise typer.Exit(code=2)
    _preflight(cfg)
    with stage2_run(cfg, "stage2-engine") as run:
        t0 = time.perf_counter()
        df = io.load_period(cfg, period)
        ctx = EngineContext.from_config(cfg)
        dec, days = run_engine(df, ctx, variant)
        elapsed = time.perf_counter() - t0
        out = ensure_dir(engine_dir(cfg))
        stem = f"{period}" if variant == "full" else f"{period}_{variant}"
        dec_path = out / f"decisions_{stem}.parquet"
        days_path = out / f"days_{stem}.csv"
        dec.to_parquet(dec_path, index=False)
        days.to_csv(days_path, index=False)
        tables = save_table(engine_summary(dec), f"stage2_engine_summary_{stem}", cfg.tables_dir)
        run.add_inputs(R.kept_path(cfg), io.features_file(cfg, "train"))
        run.add_outputs(dec_path, days_path, *tables)
        over = int((days["hours_used"] > days["capacity_h"] + 1e-6).sum())
        run.log_metrics(
            period=period,
            variant=variant,
            trades=len(dec),
            days=int(days["day"].nunique()),
            seconds=round(elapsed, 2),
            high_value_limit=ctx.dec.hv_limit,
            kept_rules=[r.id for r in ctx.kept],
            decisions=dec["action"].value_counts().to_dict(),
            reason_codes=dec["reason_code"].value_counts().to_dict(),
            needs_review=int(dec["needs_review"].sum()),
            days_over_capacity=over,
        )
    if over:
        log.error("%d day-budget cells used more hours than the capacity: a bug.", over)
        raise typer.Exit(code=1)
    log.info(
        "Engine on %s (%s): %d trades in %.1f s -> %s", period, variant, len(dec), elapsed, dec_path
    )
    for (code, action), n in dec.groupby(["reason_code", "action"]).size().items():
        log.info("  %-22s %-20s %8d", code, action, n)


def stage2_baselines(
    config: ConfigOpt = DEFAULT_CONFIG,
    deviation: DeviationOpt = None,
    retrain: Annotated[
        bool, typer.Option("--retrain", help="Retrain the multi-class XGBoost even if saved.")
    ] = False,
) -> None:
    """Phase 4: train the multi-class XGBoost (train labels, tuned on val_tune) and build every
    baseline's decisions on s2_tune."""
    cfg = _init(config)
    from settlefail.stage2 import baselines, cost, io, multiclass_xgb
    from settlefail.stage2.runs import stage2_run
    from settlefail.utils.io import ensure_dir, read_json, save_table, write_json

    prereg = _require_prereg(cfg, deviation)
    _preflight(cfg)
    summary_path = multiclass_xgb.model_dir(cfg) / "summary.json"
    with stage2_run(cfg, "stage2-baselines") as run:
        reuse = (
            not retrain
            and summary_path.exists()
            and read_json(summary_path).get("config_hash") == cfg.hash()
        )
        if reuse:
            log.info("Reusing the saved multi-class XGBoost (same config hash).")
        else:
            res = multiclass_xgb.train(cfg)
            summary = {**res["summary"], "config_hash": cfg.hash()}
            write_json(summary, summary_path)
            run.add_outputs(*save_table(res["trials"], "stage2_multiclass_xgb_trials",
                                        cfg.tables_dir))  # fmt: skip
        mc = multiclass_xgb.score(cfg, "s2_tune")
        df = io.load_period(cfg, "s2_tune")
        ep = cost.compute_frame(df, cost.CostParams.from_config(cfg)).ep
        sel, days = baselines.run_baselines(df, cfg, ep, mc)
        out = ensure_dir(io.out_dir(cfg) / "baselines")
        sel_path, days_path = out / "selections_s2_tune.parquet", out / "days_s2_tune.csv"
        sel.to_parquet(sel_path, index=False)
        days.to_csv(days_path, index=False)
        run.add_inputs(io.features_file(cfg, "train"), io.features_file(cfg, "val_tune"))
        run.add_outputs(summary_path, multiclass_xgb.scores_path(cfg, "s2_tune"), sel_path,
                        days_path)  # fmt: skip
        mcs = read_json(summary_path)
        run.log_metrics(
            prereg_commit=prereg.get("tag"),
            multiclass_reused=reuse,
            multiclass_val_tune_log_loss=mcs["val_tune_log_loss"],
            multiclass_val_tune_macro_f1=mcs["val_tune_macro_f1"],
            methods=list(baselines.METHODS),
            days_over_capacity=int((days["hours_used"] > days["capacity_h"] + 1e-6).sum()),
        )
    log.info("Wrote %s and %s", sel_path, days_path)


def stage2_simulate(
    config: ConfigOpt = DEFAULT_CONFIG, period: PeriodOpt = "s2_tune",
    deviation: DeviationOpt = None,
) -> None:  # fmt: skip
    """Phase 4: the day simulator for every method and budget, the sanity checks and the
    classification view (reads s2_tune labels)."""
    cfg = _init(config)
    _guard_period(cfg, period)
    import pandas as pd

    from settlefail.stage2 import io, metrics, simulate
    from settlefail.stage2.engine import engine_dir
    from settlefail.utils.io import ensure_dir, save_table

    prereg = _require_prereg(cfg, deviation)
    dec_path = engine_dir(cfg) / f"decisions_{period}.parquet"
    base_dir = io.out_dir(cfg) / "baselines"
    for p in (dec_path, base_dir / f"selections_{period}.parquet"):
        if not p.exists():
            log.error("%s is missing: run stage2-engine and stage2-baselines first.", p)
            raise typer.Exit(code=2)
    _preflight(cfg)
    from settlefail.stage2.runs import stage2_run

    with stage2_run(cfg, "stage2-simulate") as run:
        df = io.load_period(cfg, period)
        labels = io.load_labels(cfg, period, df["trade_id"].to_numpy())
        dec = pd.read_parquet(dec_path)
        base = pd.read_parquet(base_dir / f"selections_{period}.parquet")
        daily, oracle_days = simulate.run_all(df, labels, dec, base, cfg)
        st = cfg["stage2"]["stats"]
        summ = metrics.summary(daily, int(st["bootstrap_B"]), cfg.seed)
        cap_days = {
            "engine": pd.read_csv(engine_dir(cfg) / f"days_{period}.csv"),
            "baselines": pd.read_csv(base_dir / f"days_{period}.csv"),
            "oracle": oracle_days,
        }
        sanity = metrics.sanity_checks(daily, cap_days, cfg)
        thr = io.flagged_threshold(cfg)["threshold"]
        in_f = df[cfg["stage2"]["inputs"]["p_fail_column"]].to_numpy() >= thr
        pred = {"engine": dec["action"].to_numpy()}
        pred.update({m: base[f"class_{m}"].to_numpy() for m in
                     ("risk_only", "static", "multiclass_xgb")})  # fmt: skip
        cls, per_action, conf = metrics.classification_view(
            pred, metrics.true_classes(labels, cfg), in_f
        )
        conf_long = pd.concat(
            [c.rename_axis("true").reset_index().assign(method=m) for m, c in conf.items()],
            ignore_index=True,
        )
        out = ensure_dir(io.out_dir(cfg) / "simulate")
        daily_path = out / f"daily_{period}.parquet"
        daily.to_parquet(daily_path, index=False)
        oracle_days.to_csv(out / f"oracle_days_{period}.csv", index=False)
        tables = []
        for frame, name in (
            (summ, f"stage2_sim_summary_{period}"),
            (sanity, f"stage2_sanity_{period}"),
            (cls, f"stage2_classification_{period}"),
            (per_action, f"stage2_classification_per_action_{period}"),
            (conf_long, f"stage2_confusion_{period}"),
        ):
            tables += save_table(frame, name, cfg.tables_dir)
        run.add_inputs(dec_path, base_dir / f"selections_{period}.parquet")
        run.add_outputs(daily_path, *tables)
        fails = sanity[sanity["status"] == "FAIL"]
        run.log_metrics(
            prereg_commit=prereg.get("tag"),
            period=period,
            flagged_threshold=thr,
            trades_in_F=int(in_f.sum()),
            sanity_failed=len(fails),
        )
    for r in sanity.itertuples(index=False):
        log.info("%-5s %s (budget %s): %s", r.status, r.check, r.budget, r.detail)
    if not fails.empty:
        log.error("%d sanity check(s) failed: investigate before reporting.", len(fails))
        raise typer.Exit(code=1)


def stage2_preliminary(config: ConfigOpt = DEFAULT_CONFIG, deviation: DeviationOpt = None) -> None:
    """Phase M5: the preliminary analyses on s2_tune -> reports/stage2_preliminary.md."""
    cfg = _init(config)
    from settlefail.stage2 import experiments, report
    from settlefail.stage2.runs import stage2_run
    from settlefail.utils.io import ensure_dir, save_table, write_json

    prereg = _require_prereg(cfg, deviation)
    _preflight(cfg)
    with stage2_run(cfg, "stage2-preliminary") as run:
        res = experiments.run_preliminary(cfg)
        out = ensure_dir(experiments.prelim_dir(cfg))
        write_json(res["facts"], out / "results.json")
        res["ablation_daily"].to_parquet(out / "ablation_daily_s2_tune.parquet", index=False)
        saved = []
        for key in ("diffs", "calibration", "ablation", "confidence", "rule_support",
                    "escalation", "exact_greedy", "tier1"):  # fmt: skip
            saved += save_table(res[key], f"stage2_prelim_{key}", cfg.tables_dir)
        path, figs = report.build_preliminary(cfg)
        run.add_outputs(out / "results.json", path, *saved, *figs)
        ex = res["facts"]["exact_vs_greedy"]
        run.log_metrics(
            prereg_commit=prereg.get("tag"),
            prop3_all_ok=ex["prop3_all_ok"],
            exact_ge_greedy_all=ex["exact_ge_greedy_all"],
            needs_review=res["facts"]["needs_review"],
        )
    if not ex["prop3_all_ok"] or not ex["exact_ge_greedy_all"]:
        log.error("The exact-vs-greedy check failed on some day: a bug to investigate.")
        raise typer.Exit(code=1)
    log.info("Wrote %s", path)


def midterm_report(config: ConfigOpt = DEFAULT_CONFIG) -> None:
    """Phase M5: reports/midterm_report.md from artifacts (and .docx if pandoc is installed)."""
    cfg = _init(config)
    from settlefail.stage2 import midterm
    from settlefail.stage2.runs import stage2_run

    _preflight(cfg)
    with stage2_run(cfg, "midterm-report") as run:
        try:
            path, docx, inputs = midterm.build_midterm(cfg)
        except FileNotFoundError as exc:
            log.error("%s", exc)
            raise typer.Exit(code=2) from exc
        run.add_inputs(*inputs)
        run.add_outputs(path, *([docx] if docx else []))
        run.log_metrics(docx=bool(docx))
    log.info("Wrote %s%s", path, f" and {docx}" if docx else " (no pandoc: no .docx)")


def stage2_midterm(
    config: ConfigOpt = DEFAULT_CONFIG,
    dev: Annotated[bool, typer.Option("--dev", help="Use configs/dev.yaml.")] = False,
    deviation: DeviationOpt = None,
) -> None:
    """Phases 1-4 and M5 in order: stage2-check, stage2-docs, stage2-rules, stage2-engine,
    stage2-baselines, stage2-simulate, stage2-preliminary and midterm-report (the
    pre-registration itself is fixed by its tag and is not rerun)."""
    path = "configs/dev.yaml" if dev else config
    steps = (
        ("stage2-check", lambda: stage2_check(path)),
        ("stage2-docs", lambda: stage2_docs(path)),
        ("stage2-rules", lambda: stage2_rules(path, deviation)),
        ("stage2-engine", lambda: stage2_engine(path, "s2_tune", "full")),
        ("stage2-baselines", lambda: stage2_baselines(path, deviation, False)),
        ("stage2-simulate", lambda: stage2_simulate(path, "s2_tune", deviation)),
        ("stage2-preliminary", lambda: stage2_preliminary(path, deviation)),
        ("midterm-report", lambda: midterm_report(path)),
    )
    for i, (name, step) in enumerate(steps, 1):
        log.info("stage2-midterm step %d/%d: %s", i, len(steps), name)
        step()
    log.info("stage2-midterm finished: %d steps.", len(steps))


COMMANDS = {
    "stage2-check": stage2_check,
    "stage2-docs": stage2_docs,
    "stage2-prereg": stage2_prereg,
    "stage2-rules": stage2_rules,
    "stage2-engine": stage2_engine,
    "stage2-baselines": stage2_baselines,
    "stage2-simulate": stage2_simulate,
    "stage2-preliminary": stage2_preliminary,
    "midterm-report": midterm_report,
    "stage2-midterm": stage2_midterm,
}


def register(app: typer.Typer) -> None:
    """Add the Stage 2 commands to the main CLI."""
    for name, fn in COMMANDS.items():
        app.command(name)(fn)
