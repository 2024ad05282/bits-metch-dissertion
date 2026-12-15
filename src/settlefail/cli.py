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


@app.command("report")
def report(config: ConfigOpt = DEFAULT_CONFIG) -> None:
    """Regenerate every report from saved artifacts."""
    cfg = _init(config)
    from settlefail.evaluation.report import build_all

    for path in build_all(cfg):
        log.info("Report: %s", path)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
