"""Command-line interface for the Stage 1 pipeline.

Usage (Windows)::

    .venv\\Scripts\\python -m settlefail.cli <command> --config configs/dev.yaml

Every command reads one YAML config (``configs/dev.yaml`` or ``configs/full.yaml``).
"""

from __future__ import annotations

import logging
import sys
from typing import Annotated

import typer

from settlefail.config import DEFAULT_CONFIG, Config, load_config
from settlefail.utils.logging import setup_logging

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    help="Stage 1 settlement-fail pipeline (see docs/STAGE1_SPEC.md).",
)
log = logging.getLogger("settlefail.cli")

ConfigOpt = Annotated[
    str, typer.Option("--config", "-c", help="YAML config: configs/dev.yaml or configs/full.yaml.")
]


def _init(config: str) -> Config:
    setup_logging()
    cfg = load_config(config)
    log.info(
        "Config %s (mode=%s, hash=%s)", cfg.source.name if cfg.source else "?", cfg.mode, cfg.hash()
    )
    return cfg


def _not_ready(phase: str) -> None:
    log.error("This command belongs to %s and is not implemented yet.", phase)
    raise typer.Exit(code=2)


# --------------------------------------------------------------------------------------
# Phase 0
# --------------------------------------------------------------------------------------
@app.command("setup-check")
def setup_check(
    config: ConfigOpt = DEFAULT_CONFIG,
    write_report: Annotated[
        bool, typer.Option("--write-report/--no-write-report", help="Write reports/environment.md.")
    ] = True,
) -> None:
    """Environment report: Python, git, disk, RAM, CPU, GPU, packages and .env status."""
    cfg = _init(config)
    from settlefail.utils.io import write_text
    from settlefail.utils.secrets import env_status
    from settlefail.utils.system import render_environment_md, system_snapshot

    snap = system_snapshot(cfg.root, check_gpu_training=write_report)
    py_ok = (3, 10) <= sys.version_info[:2] <= (3, 12)
    disk_ok = snap["disk_free_gb"] >= 3
    log.info(
        "Python %s (%s)",
        snap["python_version"],
        "OK" if py_ok else "outside 3.10-3.12; accepted by the student, see decisions.md D-002",
    )
    log.info("git: %s", snap["git_version"] or "NOT FOUND")
    log.info("Disk free: %.1f GB (%s)", snap["disk_free_gb"], "OK" if disk_ok else "LOW")
    log.info(
        "RAM: %.1f GB total, %.1f GB available", snap["ram_total_gb"], snap["ram_available_gb"]
    )
    log.info(
        "CPU: %s, %s physical / %s logical cores",
        snap["cpu_name"],
        snap["cpu_physical_cores"],
        snap["cpu_logical_cores"],
    )
    log.info("GPU: %s", ", ".join(g["name"] for g in snap["gpus"]) or "none")
    log.info("XGBoost on GPU: %s (%s)", snap["xgboost_cuda"], snap["xgboost_cuda_message"])
    missing = [k for k, v in snap["packages"].items() if v is None and k != "tabpfn-client"]
    log.info("Packages: %s", "all present" if not missing else f"MISSING {missing}")

    status = env_status(cfg.root, cfg["tabpfn"]["token_env"])
    log.info(".env file present: %s", "yes" if status["env_file"] else "no")
    log.info("%s set: %s", cfg["tabpfn"]["token_env"], "yes" if status["token_set"] else "no")
    if not status["env_file"]:
        log.info(
            "To use TabPFN later: copy .env.example to .env and paste your token there "
            "yourself, in your own editor (never in chat)."
        )

    if write_report:
        path = write_text(
            cfg.root / "reports" / "environment.md", render_environment_md(snap, py_ok, disk_ok)
        )
        log.info("Wrote %s", path.relative_to(cfg.root).as_posix())
    if missing or not disk_ok or not snap["git_version"]:
        raise typer.Exit(code=1)


# --------------------------------------------------------------------------------------
# Later phases (filled in phase by phase)
# --------------------------------------------------------------------------------------
@app.command("download")
def download(config: ConfigOpt = DEFAULT_CONFIG) -> None:
    """Phase 1: download the dataset snapshot (never truth/)."""
    cfg = _init(config)
    from settlefail.data.download import download as do_download
    from settlefail.utils.manifest import RunContext

    with RunContext(cfg, "download") as run:
        manifest = do_download(cfg)
        run.add_outputs(manifest)


@app.command("build-data")
def build_data(config: ConfigOpt = DEFAULT_CONFIG) -> None:
    """Phase 1: interim + processed layers, validation, dev sample."""
    cfg = _init(config)
    from settlefail.data.build import build_data as do_build
    from settlefail.data.load import trade_files
    from settlefail.utils.manifest import RunContext

    with RunContext(cfg, "build-data") as run:
        run.add_inputs(*trade_files(cfg), cfg.raw_dir / "data" / "reference" / "calendar.parquet")
        result = do_build(cfg)
        run.add_outputs(*result["written"])
        run.log_metrics(**result["metrics"])


@app.command("audit")
def audit(config: ConfigOpt = DEFAULT_CONFIG) -> None:
    """Phase 2: data audit -> reports/01_data_audit.md."""
    cfg = _init(config)
    from settlefail.audit.audit import run_audit
    from settlefail.data.load import SPLITS, split_path
    from settlefail.evaluation.report import build_audit_report
    from settlefail.utils.manifest import RunContext

    with RunContext(cfg, "audit") as run:
        run.add_inputs(*(split_path(cfg, s) for s in SPLITS))
        summary = run_audit(cfg)
        run.add_outputs(build_audit_report(cfg))
        run.log_metrics(**{k: v for k, v in summary.items() if k.endswith("flags")})


@app.command("eda")
def eda(config: ConfigOpt = DEFAULT_CONFIG) -> None:
    """Phase 3: exploratory data analysis -> reports/02_eda.md."""
    cfg = _init(config)
    from settlefail.data.load import SPLITS, split_path
    from settlefail.eda.eda import run_eda
    from settlefail.evaluation.report import build_eda_report
    from settlefail.utils.manifest import RunContext

    with RunContext(cfg, "eda") as run:
        run.add_inputs(*(split_path(cfg, s) for s in SPLITS))
        summary = run_eda(cfg)
        run.add_outputs(build_eda_report(cfg))
        run.log_metrics(
            fail_rate_train_val=summary["overall"]["fail_rate"],
            thin_segments=len(summary["thin_segments"]),
            top10_share_of_fails=summary["concentration"]["share_of_fails"],
        )


@app.command("train-baselines")
def train_baselines(config: ConfigOpt = DEFAULT_CONFIG) -> None:
    """Phase 4: preprocessor, logistic regression and tuned XGBoost; val_cal metrics."""
    cfg = _init(config)
    from settlefail.data.load import split_path
    from settlefail.evaluation.report import build_results_report
    from settlefail.models.baselines import run_baselines
    from settlefail.utils.manifest import RunContext

    with RunContext(cfg, "train-baselines") as run:
        run.add_inputs(*(split_path(cfg, s) for s in ("train", "val_tune", "val_cal")))
        summary = run_baselines(cfg)
        run.add_outputs(
            cfg.models_dir / "preprocessor.joblib",
            cfg.models_dir / "logreg.joblib",
            cfg.models_dir / "xgb.ubj",
            build_results_report(cfg),
        )
        run.log_metrics(
            lr_C=summary["lr"]["C"],
            xgb_device=summary["xgb"]["device"],
            xgb_val_tune_pr_auc=summary["xgb"]["val_tune_pr_auc"],
            **{f"val_cal_pr_auc_{m}": v for m, v in summary["headline"].items()},
        )


@app.command("train-reason")
def train_reason(config: ConfigOpt = DEFAULT_CONFIG) -> None:
    """Phase 5: reason model P(reason | fail) -> reports/04_reason_model.md."""
    cfg = _init(config)
    from settlefail.data.load import split_path
    from settlefail.evaluation.report import build_reason_report
    from settlefail.models.reason import run_reason
    from settlefail.utils.manifest import RunContext

    with RunContext(cfg, "train-reason") as run:
        run.add_inputs(*(split_path(cfg, s) for s in ("train", "val_tune", "val_cal", "test")))
        summary = run_reason(cfg)
        run.add_outputs(
            cfg.models_dir / "reason_logreg.joblib",
            cfg.models_dir / "reason_xgb.ubj",
            build_reason_report(cfg),
        )
        run.log_metrics(selected=summary["selected"], mcnemar_p=summary["mcnemar"]["p"])


@app.command("calibrate")
def calibrate(config: ConfigOpt = DEFAULT_CONFIG) -> None:
    """Phase 6: Platt vs isotonic calibration on val_cal (day-blocked cross-fitting)."""
    cfg = _init(config)
    from settlefail.data.load import split_path
    from settlefail.evaluation.report import build_calibration_report
    from settlefail.models.baselines import score_path
    from settlefail.models.phase6 import calibrated_path, run_calibration
    from settlefail.utils.manifest import RunContext

    with RunContext(cfg, "calibrate") as run:
        run.add_inputs(split_path(cfg, "val_cal"), score_path(cfg, "val_cal"))
        summary = run_calibration(cfg)
        run.add_outputs(calibrated_path(cfg), build_calibration_report(cfg))
        run.log_metrics(selected=summary["selected"])


@app.command("explain")
def explain(config: ConfigOpt = DEFAULT_CONFIG) -> None:
    """Phase 6: TreeSHAP top-3 features per trade for val_cal and test (features only)."""
    cfg = _init(config)
    from settlefail.data.load import split_path
    from settlefail.evaluation.report import build_calibration_report
    from settlefail.models.phase6 import run_explain, shap_path
    from settlefail.utils.manifest import RunContext

    with RunContext(cfg, "explain") as run:
        run.add_inputs(split_path(cfg, "val_cal"), split_path(cfg, "test"))
        summary = run_explain(cfg)
        outputs = [shap_path(cfg, s) for s in ("val_cal", "test")]
        if (cfg.outputs_dir / "calibration" / "calibration_summary.json").exists():
            outputs.append(build_calibration_report(cfg))
        run.add_outputs(*outputs)
        run.log_metrics(max_additivity_error=summary["max_additivity_error"])


@app.command("tabpfn-score")
def tabpfn_score(
    config: ConfigOpt = DEFAULT_CONFIG,
    smoke: Annotated[
        bool, typer.Option("--smoke", help="Tiny access test: about 250 dev rows, one API call.")
    ] = False,
    quote: Annotated[
        bool,
        typer.Option("--quote", help="Price the planned API calls (free: only row counts sent)."),
    ] = False,
    strategies: Annotated[
        str | None,
        typer.Option(
            "--strategies",
            help="Comma-separated subset of tabpfn.strategies for this run (e.g. "
            "full_train,random,failure_enriched); recorded in the run manifest.",
        ),
    ] = None,
    nn_method: Annotated[
        str | None,
        typer.Option("--nn-method", help="Override tabpfn_runtime.nn_method: topup or radius."),
    ] = None,
) -> None:
    """Phase 7: TabPFN through the Prior Labs API (runs in .venv-tabpfn, D-028)."""
    cfg = _init(config)
    if nn_method:
        if nn_method not in ("topup", "radius"):
            log.error("--nn-method must be topup or radius (got %s)", nn_method)
            raise typer.Exit(code=2)
        data = cfg.to_dict()
        data["tabpfn_runtime"]["nn_method"] = nn_method
        cfg = Config(data, source=cfg.source, root=cfg.root)
        log.info("Nearest-neighbour method for this run: %s", nn_method)
    if strategies:
        chosen = [s.strip() for s in strategies.split(",") if s.strip()]
        unknown = sorted(set(chosen) - set(cfg["tabpfn"]["strategies"]))
        if unknown or "full_train" not in chosen:
            log.error("--strategies must include full_train and come from %s (got %s)",
                      cfg["tabpfn"]["strategies"], chosen)  # fmt: skip
            raise typer.Exit(code=2)
        data = cfg.to_dict()
        data["tabpfn"]["strategies"] = chosen
        cfg = Config(data, source=cfg.source, root=cfg.root)
        log.info("Strategies for this run: %s", ", ".join(chosen))
    if quote:
        from settlefail.models.tabpfn import TabPFNCheckpoint, quote_costs
        from settlefail.utils.io import df_to_markdown

        try:
            table = quote_costs(cfg)
        except TabPFNCheckpoint as exc:
            log.error("%s", exc)
            raise typer.Exit(code=3) from exc
        typer.echo(df_to_markdown(table, digits=1))
        return
    from settlefail.data.load import split_path
    from settlefail.models.tabpfn import TabPFNCheckpoint, run_smoke
    from settlefail.utils.manifest import RunContext

    if not smoke:
        from settlefail.evaluation.report import build_results_report
        from settlefail.models import baselines, phase6
        from settlefail.models.phase7 import run_tabpfn, summary_path

        with RunContext(cfg, "tabpfn-score") as run:
            run.add_inputs(
                *(split_path(cfg, s) for s in ("train", "val_tune", "val_cal")),
                baselines.score_path(cfg, "val_cal"),
                phase6.calibrated_path(cfg),
                cfg.models_dir / "preprocessor.joblib",
            )
            try:
                summary = run_tabpfn(cfg)
            except TabPFNCheckpoint as exc:
                log.error("%s", exc)
                raise typer.Exit(code=3) from exc
            run.add_outputs(summary_path(cfg), build_results_report(cfg))
            vc = summary.get("val_cal") or {}
            run.log_metrics(
                complete=summary["complete"],
                jobs_finished=summary["jobs"]["finished"],
                jobs_total=summary["jobs"]["total"],
                tokens_this_run=summary["tokens"]["charged_this_run"],
                best_strategy=summary["best_strategy"],
                **{f"val_cal_pr_auc_{m}": v for m, v in (vc.get("pr_auc") or {}).items()},
            )
            if not summary["complete"]:
                log.warning(
                    "Partial run: %d of %d TabPFN jobs finished. %s",
                    summary["jobs"]["finished"],
                    summary["jobs"]["total"],
                    (summary.get("stopped") or {}).get("message", ""),
                )
        return

    with RunContext(cfg, "tabpfn-score-smoke") as run:
        run.add_inputs(split_path(cfg, "train"), split_path(cfg, "val_tune"))
        try:
            summary = run_smoke(cfg)
        except TabPFNCheckpoint as exc:
            log.error("%s", exc)
            raise typer.Exit(code=3) from exc
        run.add_outputs(cfg.outputs_dir / "tabpfn" / "smoke_result.json")
        run.log_metrics(
            status=summary["status"],
            model_path=summary["model_path"],
            client=summary["versions"]["tabpfn-client"],
            fit_s=summary["calls"][0]["seconds"],
            predict_s=summary["calls"][1]["seconds"],
            tokens_used=summary["tokens_used"],
        )
        log.info(
            "TabPFN smoke test ok: fit %.1f s, predict %.1f s, tokens used %s, "
            "P(fail) range %.4f-%.4f",
            summary["calls"][0]["seconds"],
            summary["calls"][1]["seconds"],
            summary["tokens_used"],
            summary["p_fail_min"],
            summary["p_fail_max"],
        )


@app.command("route")
def route(config: ConfigOpt = DEFAULT_CONFIG) -> None:
    """Phase 8: route segments to XGBoost or TabPFN on val_cal (calibrated scores, no API)."""
    cfg = _init(config)
    from settlefail.data.load import split_path
    from settlefail.evaluation.report import build_results_report
    from settlefail.models import phase6, phase7
    from settlefail.models.routing import run_routing, score_path, summary_path
    from settlefail.utils.manifest import RunContext

    with RunContext(cfg, "route") as run:
        run.add_inputs(
            split_path(cfg, "train"),
            split_path(cfg, "val_cal"),
            phase6.calibrated_path(cfg),
            phase7.score_path(cfg, "val_cal"),
        )
        try:
            summary = run_routing(cfg)
        except FileNotFoundError as exc:
            log.error("%s", exc)
            raise typer.Exit(code=2) from exc
        run.add_outputs(
            score_path(cfg),
            summary_path(cfg),
            cfg.models_dir / "routing.json",
            build_results_report(cfg),
        )
        run.log_metrics(
            N=summary["N"],
            segments_to_tabpfn=summary["segments_to_tabpfn"],
            share_to_tabpfn=summary["share_to_tabpfn"],
            **{f"val_cal_pr_auc_{m}": v for m, v in summary["pr_auc"].items()},
        )
        log.info(
            "Routing: N = %d, %d segments and %.1f%% of val_cal trades to TabPFN; "
            "routed PR-AUC %.4f vs XGBoost %.4f vs TabPFN %.4f (calibrated, in-sample)",
            summary["N"],
            summary["segments_to_tabpfn"],
            100 * summary["share_to_tabpfn"],
            summary["pr_auc"]["routed"],
            summary["pr_auc"]["xgb"],
            summary["pr_auc"]["tabpfn"],
        )


@app.command("evaluate")
def evaluate(
    config: ConfigOpt = DEFAULT_CONFIG,
    final: Annotated[
        bool,
        typer.Option(
            "--final",
            help="The one-time test evaluation (needs the stage1-freeze tag; checkpoint 4).",
        ),
    ] = False,
    quote: Annotated[
        bool,
        typer.Option(
            "--quote", help="With --final: price the TabPFN test jobs (free) and stop; no label."
        ),
    ] = False,
    force: Annotated[
        bool, typer.Option("--force", help="With --final: run again although the lock exists.")
    ] = False,
    reason: Annotated[
        str | None,
        typer.Option("--reason", help="Why --force is needed; appended to docs/decisions.md."),
    ] = None,
) -> None:
    """Phase 9: the evaluation harness on val_cal; --final for the one-time test evaluation."""
    cfg = _init(config)
    from settlefail.data.load import split_path
    from settlefail.evaluation import phase9
    from settlefail.evaluation.report import build_results_report
    from settlefail.models.tabpfn import TabPFNCheckpoint
    from settlefail.utils.io import df_to_markdown
    from settlefail.utils.manifest import RunContext

    if (quote or force or reason) and not final:
        log.error("--quote, --force and --reason go with --final")
        raise typer.Exit(code=2)
    models = [
        cfg.models_dir / f
        for f in (
            "preprocessor.joblib",
            "logreg.joblib",
            "xgb.ubj",
            "calibrators.joblib",
            "thresholds.json",
            "tabpfn_calibrators.joblib",
            "tabpfn_calibration.json",
            "routing.json",
        )
    ]
    if not final:
        with RunContext(cfg, "evaluate") as run:
            run.add_inputs(split_path(cfg, "val_cal"), *models)
            try:
                s = phase9.run_validation(cfg)
            except FileNotFoundError as exc:
                log.error("%s", exc)
                raise typer.Exit(code=2) from exc
            run.add_outputs(phase9.summary_path(cfg, "val_cal"), build_results_report(cfg))
            run.log_metrics(
                rescoring_max_abs_diff=max(s["rescoring_check"].values()),
                **{f"val_cal_pr_auc_{m}": v for m, v in s["pr_auc"]["sample"].items()},
            )
        log.info(
            "Phase 9 dry run on val_cal done (no test label read). The one-time test run is "
            "`evaluate --final`, after the stage1-freeze tag."
        )
        return

    if quote:
        try:
            s = phase9.run_final(cfg, quote_only=True)
        except TabPFNCheckpoint as exc:
            log.error("%s", exc)
            raise typer.Exit(code=3) from exc
        info = s["tabpfn"]
        jobs = info.get("jobs")
        if jobs is not None:
            cols = ["job", "scored", "context_rows", "scored_rows", "status", "quoted_tokens"]
            typer.echo(df_to_markdown(jobs[cols], digits=0))
        b = info.get("budget") or {}
        log.info(
            "Test: %s trades; comparison sample %s; routed to TabPFN %s; TabPFN would score %s",
            f"{info['test_rows']:,}",
            f"{info['sample_rows']:,}",
            f"{info['routed_rows']:,}",
            f"{info['tabpfn_rows']:,}",
        )
        if b:
            log.info(
                "Quoted %s tokens for %d pending jobs; account usage %s of %s (remaining %s; "
                "checkpoint 6 above %s); logged today %s of the daily %s",
                f"{b['quoted_tokens']:,}",
                b["pending_jobs"],
                b["used"],
                b["limit"],
                b["remaining"],
                b["ask_above"],
                f"{b['logged_today']:,}",
                f"{b['daily_limit']:,}",
            )
        else:
            log.info("Every TabPFN test job is already finished: nothing to pay.")
        return

    with RunContext(cfg, "evaluate-final") as run:
        run.add_inputs(*(split_path(cfg, sp) for sp in ("train", "test")), *models)
        try:
            s = phase9.run_final(cfg, force=force, reason_text=reason)
        except phase9.LockError as exc:
            log.error("%s", exc)
            raise typer.Exit(code=4) from exc
        except TabPFNCheckpoint as exc:
            log.error("%s", exc)
            raise typer.Exit(code=3) from exc
        except FileNotFoundError as exc:
            log.error("%s", exc)
            raise typer.Exit(code=2) from exc
        if not s.get("complete"):
            stop = s.get("stopped") or {}
            log.warning(
                "Stopped before any test label was read (%s): %s",
                stop.get("reason"),
                stop.get("message"),
            )
            run.log_metrics(complete=False, stopped=stop.get("reason"))
            raise typer.Exit(code=5)
        run.add_outputs(
            phase9.lock_path(cfg),
            phase9.summary_path(cfg, "test"),
            phase9.test_scores_path(cfg),
            build_results_report(cfg),
        )
        run.log_metrics(
            complete=True,
            tokens_this_run=(s.get("tabpfn") or {}).get("tokens_this_run"),
            **{f"test_sample_pr_auc_{m}": v for m, v in s["pr_auc"]["sample"].items()},
            **{f"test_full_pr_auc_{m}": v for m, v in s["pr_auc"]["full"].items()},
        )
    log.info("One-time test evaluation complete; lock written to %s", phase9.lock_path(cfg))


@app.command("export-stage2")
def export_stage2(config: ConfigOpt = DEFAULT_CONFIG) -> None:
    """Phase 9: the Stage 2 contract files (val_cal; test after `evaluate --final`)."""
    cfg = _init(config)
    from settlefail.evaluation import phase9, stage2
    from settlefail.utils.manifest import RunContext

    with RunContext(cfg, "export-stage2") as run:
        run.add_inputs(*stage2.input_files(cfg))
        try:
            summary = stage2.export(cfg)
        except (FileNotFoundError, phase9.LockError) as exc:
            log.error("%s", exc)
            raise typer.Exit(code=2) from exc
        outputs = [stage2.schema_path(cfg), stage2.contract_doc_path(cfg)]
        for split in summary["splits"]:
            outputs += [stage2.scores_path(cfg, split), stage2.labels_path(cfg, split)]
        run.add_outputs(*outputs)
        run.log_metrics(splits=list(summary["splits"]), test_exported=summary["test_exported"])
    if not summary["test_exported"]:
        log.info("Test contract files follow after `evaluate --final` (they read test labels).")


# --------------------------------------------------------------------------------------
# Phase 10
# --------------------------------------------------------------------------------------
def _quote_experiments(cfg: Config, names: list[str]) -> None:
    """Price the pending TabPFN jobs of ``names`` (free); a job shared by two experiments (the
    context selection reuses the learning-curve and sweep jobs) is counted once."""
    from settlefail.experiments import common as c
    from settlefail.experiments import run_experiment

    seen: dict[str, int] = {}
    budget: dict = {}
    for n in names:
        info = run_experiment(cfg, n, quote_only=True).get("tabpfn") or {}
        quotes = info.get("quotes") or {}
        new = {k: v for k, v in quotes.items() if k not in seen}
        seen.update(new)
        budget = info.get("budget") or budget
        log.info(
            "%s: %d TabPFN jobs (%d finished, %d pending); pending quoted at %s tokens, %s of "
            "them not counted by an earlier experiment",
            n,
            info.get("jobs", 0),
            info.get("reused", 0),
            info.get("pending", 0),
            f"{sum(quotes.values()):,}",
            f"{sum(new.values()):,}",
        )
    total = sum(seen.values())
    spent, approved = c.spent_tokens(cfg), int(cfg["experiments"]["approved_tokens"])
    log.info(
        "All pending jobs: %s tokens. Phase 10 has used %s of the %s approved (left: %s).",
        f"{total:,}",
        f"{spent:,}",
        f"{approved:,}",
        f"{approved - spent:,}",
    )
    if budget:
        log.info(
            "Account: %s used of %s (remaining %s); logged today %s of the daily %s.",
            budget.get("used"),
            budget.get("limit"),
            budget.get("remaining"),
            f"{budget.get('logged_today', 0):,}",
            f"{budget.get('daily_limit', 0):,}",
        )
    if spent + total > approved:
        log.warning("The plan is above the approved budget: checkpoint 6, ask the student.")


@app.command("experiment")
def experiment(
    name: Annotated[
        str,
        typer.Argument(
            help="learning-curve, failure-rate, cold-start, drift, context-selection, "
            "calibration, or all (cheapest first; stops at the first one not finished)."
        ),
    ],
    config: ConfigOpt = DEFAULT_CONFIG,
    quote: Annotated[
        bool, typer.Option("--quote", help="Price the pending TabPFN jobs (free) and stop.")
    ] = False,
    daily_limit: Annotated[
        int | None,
        typer.Option(
            "--daily-limit",
            help="Override the project's own daily token guard (tabpfn_runtime."
            "daily_limit_tokens) for this run, e.g. after a key change (D-037); the API still "
            "enforces its own limit.",
        ),
    ] = None,
    analysis_only: Annotated[
        bool,
        typer.Option(
            "--analysis-only",
            help="Recompute the tables from the saved predictions only: no model is fitted and "
            "no API call is made; stops (exit 2) if a fit or a TabPFN job is not saved (D-039).",
        ),
    ] = False,
) -> None:
    """Phase 10: the TabPFN-vs-XGBoost study (after the one-time test evaluation).

    Exit codes: 2 missing inputs (or, with --analysis-only, a missing saved result),
    3 checkpoint 6 (budget), 4 no test evaluation yet, 5 stopped by the daily limit (run again
    after 00:00 UTC; finished jobs are reused)."""
    cfg = _init(config)
    from settlefail.evaluation import phase9
    from settlefail.experiments import MODULES, ORDER, run_experiment
    from settlefail.experiments import common as c
    from settlefail.experiments.report import build_study_report
    from settlefail.models.tabpfn import ApiBlocked, TabPFNCheckpoint
    from settlefail.utils.manifest import RunContext

    if quote and analysis_only:
        log.error("--quote and --analysis-only exclude each other")
        raise typer.Exit(code=2)
    if daily_limit is not None:
        data = cfg.to_dict()
        data["tabpfn_runtime"]["daily_limit_tokens"] = int(daily_limit)
        cfg = Config(data, source=cfg.source, root=cfg.root)
        log.info("Daily token guard for this run: %s", f"{int(daily_limit):,}")
    names = list(ORDER) if name == "all" else [name]
    if any(n not in MODULES for n in names):
        log.error("Unknown experiment %r; choose from %s, or all", name, ", ".join(ORDER))
        raise typer.Exit(code=2)
    if quote:
        try:
            _quote_experiments(cfg, names)
        except phase9.LockError as exc:
            log.error("%s", exc)
            raise typer.Exit(code=4) from exc
        except TabPFNCheckpoint as exc:
            log.error("%s", exc)
            raise typer.Exit(code=3) from exc
        return
    for n in names:
        with RunContext(cfg, f"experiment-{n}") as run:
            run.add_inputs(*c.input_files(cfg))
            run.log_metrics(analysis_only=analysis_only)
            try:
                s = run_experiment(cfg, n, analysis_only=analysis_only)
            except phase9.LockError as exc:
                log.error("%s", exc)
                raise typer.Exit(code=4) from exc
            except TabPFNCheckpoint as exc:
                log.error("%s", exc)
                raise typer.Exit(code=3) from exc
            except (FileNotFoundError, c.StudyError, ApiBlocked) as exc:
                log.error("%s", exc)
                raise typer.Exit(code=2) from exc
            tab = s.get("tabpfn") or {}
            if not s.get("complete"):
                stop = s.get("stopped") or {}
                log.warning(
                    "%s stopped (%s): %s", n, stop.get("reason"), stop.get("message")
                )  # fmt: skip
                run.log_metrics(
                    complete=False,
                    stopped=stop.get("reason"),
                    tokens_charged=tab.get("tokens_charged"),
                    study_spent=c.spent_tokens(cfg),
                )
                raise typer.Exit(code=5)
            run.add_outputs(c.summary_path(cfg, n))
            try:
                run.add_outputs(build_study_report(cfg))
            except Exception:  # the results are saved; the report can be rebuilt with `report`
                log.exception("Could not rebuild reports/06_tabpfn_study.md")
            run.log_metrics(
                complete=True,
                tokens_charged=tab.get("tokens_charged"),
                study_spent=c.spent_tokens(cfg),
            )
        log.info(
            "Experiment %s complete; Phase 10 TabPFN jobs have used %s tokens in all",
            n,
            f"{c.spent_tokens(cfg):,}",
        )


@app.command("report")
def report(config: ConfigOpt = DEFAULT_CONFIG) -> None:
    """Regenerate every report from saved artifacts."""
    cfg = _init(config)
    from settlefail.evaluation.report import build_all, report_inputs
    from settlefail.utils.manifest import RunContext

    with RunContext(cfg, "report") as run:
        run.add_inputs(*report_inputs(cfg))
        built = build_all(cfg)
        run.add_outputs(*built)
        run.log_metrics(reports=[p.name for p in built])
    for path in built:
        log.info("Report: %s", path)


# --------------------------------------------------------------------------------------
# Phase 11
# --------------------------------------------------------------------------------------
ALL_STEPS = (
    "setup-check",
    "download",
    "build-data",
    "audit",
    "eda",
    "train-baselines",
    "train-reason",
    "calibrate",
    "explain",
    "tabpfn-score",
    "route",
    "evaluate",
    "export-stage2",
    "report",
)


def _step(name: str):
    """The command function of step ``name``, looked up when called (tests replace them)."""
    return globals()[name.replace("-", "_")]


@app.command("all")
def run_all(
    config: ConfigOpt = DEFAULT_CONFIG,
    start: Annotated[
        str | None, typer.Option("--from", help="Resume at this step (skip the earlier ones).")
    ] = None,
) -> None:
    """Every step in order: setup-check, download, build-data, audit, eda, train-baselines,
    train-reason, calibrate, explain, tabpfn-score, route, evaluate (val_cal), export-stage2,
    report. Not included: the one-time test run (`evaluate --final`, checkpoint 4) and the
    Phase 10 experiments (`experiment all`, hours and tokens). TabPFN jobs already on disk are
    reused; new ones are priced first and stop at checkpoint 6."""
    import time

    cfg = _init(config)
    from settlefail.evaluation import phase9

    if phase9.lock_path(cfg).exists():
        log.error(
            "The one-time test evaluation of this outputs folder is done (%s): `all` would "
            "retrain the models it froze. Reproduce in a fresh clone (or another outputs folder).",
            phase9.lock_path(cfg),
        )
        raise typer.Exit(code=4)
    steps = list(ALL_STEPS)
    if start is not None:
        if start not in steps:
            log.error("--from must be one of %s", ", ".join(steps))
            raise typer.Exit(code=2)
        steps = steps[steps.index(start) :]
    t_all = time.perf_counter()
    for name in steps:
        log.info("==== all: %s ====", name)
        t0 = time.perf_counter()
        _step(name)(config=config)
        log.info("==== all: %s done in %.0f s ====", name, time.perf_counter() - t0)
    log.info(
        "all: %d steps done in %.1f min. Next: `evaluate --final` (once, after the "
        "stage1-freeze tag; ask first), then `experiment all`.",
        len(steps),
        (time.perf_counter() - t_all) / 60,
    )


# Stage 2 commands (docs/STAGE2_MIDTERM_SPEC.md, section 6) live in their own module
from settlefail.stage2.cli import register as _register_stage2  # noqa: E402

_register_stage2(app)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
