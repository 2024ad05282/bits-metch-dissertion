"""TabPFN through the Prior Labs API (Phase 7).

The client ``tabpfn-client`` lives in its own environment, ``.venv-tabpfn`` (decisions.md D-028).
This module stays in the main environment. It builds model inputs only through
``get_model_inputs()``, writes them to a job folder, starts ``tabpfn_worker.py`` in the TabPFN
environment, and checks and logs what comes back.

Wrapper (spec Phase 7, step 2): ``score_job`` sends one context and the rows to score as one
job. Jobs are keyed by a hash of the context, the scored rows, ``model_path``,
``n_estimators`` and the seed, so a finished job is never paid for twice and an interrupted
run resumes for free. Network errors are retried with exponential backoff; quota refusals stop
the run (checkpoint 6). Every API call is logged in ``outputs[/dev]/tabpfn_usage.csv``.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import logging
import subprocess
import sys
import time
from collections.abc import Iterator
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil

from settlefail.config import Config
from settlefail.data.load import SPLITS, load_split, split_path
from settlefail.features.preprocess import FeatureSpec, get_model_inputs
from settlefail.utils.io import ensure_dir, write_json
from settlefail.utils.secrets import env_status

log = logging.getLogger(__name__)

WORKER = Path(__file__).with_name("tabpfn_worker.py")
USAGE_COLUMNS = ["timestamp", "mode", "job", "call", "rows", "features", "seconds", "tokens"]


class TabPFNCheckpoint(RuntimeError):
    """A stop-and-ask checkpoint (token missing or rejected, quota): the student must act.

    ``status`` is what caused it: a worker status (``no_token``, ``auth_failed``,
    ``over_budget``, ``quota``) or a wrapper reason (``charged_unknown``, ``plan_over_budget``,
    ``quote_mismatch``).
    """

    def __init__(self, message: str, status: str = "") -> None:
        super().__init__(message)
        self.status = status


class ApiBlocked(RuntimeError):
    """An API call was about to be made inside ``api_blocked()``; nothing was sent."""


_API_BLOCKED: ContextVar[str | None] = ContextVar("api_blocked", default=None)


@contextlib.contextmanager
def api_blocked(reason: str) -> Iterator[None]:
    """Inside this block the worker is never started: every would-be API call (scoring, quote,
    smoke test) raises ``ApiBlocked`` instead. Saved price quotes are still read from disk."""
    token = _API_BLOCKED.set(reason)
    try:
        yield
    finally:
        _API_BLOCKED.reset(token)


def _check_api_allowed(what: str) -> None:
    reason = _API_BLOCKED.get()
    if reason is not None:
        raise ApiBlocked(f"{reason}: no API call was made ({what})")


def worker_python(cfg: Config) -> Path:
    venv = cfg.root / cfg["tabpfn_runtime"]["venv"]
    exe = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if not exe.exists():
        raise FileNotFoundError(
            f"TabPFN environment not found at {venv}. Create it as described in the README "
            "(requirements-tabpfn.lock.txt)."
        )
    return exe


def model_version(model_path: str) -> str:
    """``v4_default`` -> ``v4`` (the name ``estimate_cost`` expects)."""
    return model_path.split("_")[0]


def job_dir(cfg: Config, name: str) -> Path:
    return cfg.outputs_dir / "tabpfn" / "jobs" / name


def write_job(
    cfg: Config,
    name: str,
    X_ctx: pd.DataFrame,
    y_ctx: np.ndarray,
    X_score: pd.DataFrame,
    **options: Any,
) -> Path:
    """Write one API job. Inputs must already come from ``get_model_inputs()``."""
    spec = FeatureSpec.from_config(cfg)
    for X in (X_ctx, X_score):
        if tuple(X.columns) != spec.features:
            raise ValueError("TabPFN inputs must be exactly the 20 model features, in order")
    tcfg = cfg["tabpfn"]
    out = ensure_dir(job_dir(cfg, name))
    for stale in ("proba.parquet", "result.json"):
        (out / stale).unlink(missing_ok=True)
    X_ctx.reset_index(drop=True).to_parquet(out / "X_ctx.parquet", index=False)
    pd.DataFrame({"y": np.asarray(y_ctx, dtype=np.int8)}).to_parquet(
        out / "y_ctx.parquet", index=False
    )
    X_score.reset_index(drop=True).to_parquet(out / "X_score.parquet", index=False)
    job = {
        "name": name,
        "model_path": tcfg["model_path"],
        "model_version": model_version(tcfg["model_path"]),
        "n_estimators": tcfg["n_estimators"],
        "random_state": cfg.seed,
        "categorical_indices": list(range(len(spec.categorical))),
        "api_url_env": tcfg["api_url_env"],
        "token_env": tcfg["token_env"],
        "quota_ask_fraction": tcfg["quota_ask_fraction"],
        **options,
    }
    write_json(job, out / "job.json")
    return out


def _tree_rss(proc: psutil.Process) -> int:
    """Resident memory of a process and its children (a Windows venv ``python.exe`` is a
    launcher that runs the interpreter as a child process)."""
    total = 0
    with contextlib.suppress(psutil.Error):
        for p in (proc, *proc.children(recursive=True)):
            with contextlib.suppress(psutil.Error):
                total += p.memory_info().rss
    return total


def run_worker(cfg: Config, out: Path) -> dict:
    """Run the worker on a job folder and return its ``result.json``.

    Adds ``local``: the worker's wall-clock seconds and its peak resident memory. That memory is
    client-side only (reading the inputs, uploading, receiving the probabilities); the model runs
    on the Prior Labs servers.
    """
    cmd = [str(worker_python(cfg)), "-I", str(WORKER), str(out)]
    timeout = float(cfg["tabpfn_runtime"]["worker_timeout_s"])
    peak, t0 = 0, time.perf_counter()
    with (
        (out / "worker_stdout.txt").open("wb") as fo,
        (out / "worker_stderr.txt").open("wb") as fe,
    ):
        proc = subprocess.Popen(cmd, stdout=fo, stderr=fe, cwd=cfg.root)
        ps = psutil.Process(proc.pid)
        while True:
            try:
                code = proc.wait(timeout=0.5)
                break
            except subprocess.TimeoutExpired:
                peak = max(peak, _tree_rss(ps))
                if time.perf_counter() - t0 > timeout:
                    for child in ps.children(recursive=True):
                        with contextlib.suppress(psutil.Error):
                            child.kill()
                    proc.kill()
                    proc.wait()
                    raise TimeoutError(
                        f"TabPFN worker still running after {timeout:.0f} s and was stopped; "
                        f"check the usage page before rerunning (see {out})"
                    ) from None
    seconds = time.perf_counter() - t0
    result_path = out / "result.json"
    if not result_path.exists():
        raise RuntimeError(
            f"TabPFN worker exited with code {code} without a result; "
            f"see {out / 'worker_stderr.txt'}"
        )
    result = json.loads(result_path.read_text(encoding="utf-8"))
    result["local"] = {
        "wall_seconds": round(seconds, 3),
        "worker_peak_mem_mb": round(peak / 2**20, 1),
        "exit_code": code,
    }
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def append_usage(cfg: Config, result: dict) -> Path:
    """Append the job's API calls to ``outputs[/dev]/tabpfn_usage.csv``."""
    path = cfg.outputs_dir / "tabpfn_usage.csv"
    new = not path.exists()
    tokens = result.get("tokens_used")  # measured with get_api_usage before and after
    if tokens is None and result.get("status") == "ok":
        tokens = result.get("estimate", {}).get("tokens")  # usage unreadable: the quote
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if new:
            writer.writerow(USAGE_COLUMNS)
        for i, call in enumerate(result.get("calls", [])):
            writer.writerow(
                [
                    call["at"],
                    cfg.mode,
                    result["job"],
                    call["call"],
                    call["rows"],
                    call["features"],
                    call["seconds"],
                    tokens if call["call"] == "predict" or i == len(result["calls"]) - 1 else "",
                ]
            )
    return path


def check_proba(proba: pd.DataFrame, n_rows: int) -> dict:
    values = proba.to_numpy(dtype=float)
    row_sums = values.sum(axis=1)
    checks = {
        "rows": len(proba) == n_rows,
        "two_classes": list(proba.columns) == ["p_0", "p_1"],
        "in_unit_interval": bool(((values >= 0) & (values <= 1)).all()),
        "rows_sum_to_1": bool(np.allclose(row_sums, 1.0, atol=1e-6)),
    }
    return checks


def raise_for_checkpoint(result: dict, token_env: str) -> None:
    status = result.get("status")
    if status == "no_token":
        raise TabPFNCheckpoint(
            f"Checkpoint 2: {token_env} is not set. Please add your Prior Labs token to .env "
            "yourself (never in chat), then run the command again.",
            status,
        )
    if status == "auth_failed":
        raise TabPFNCheckpoint(
            "Checkpoint 2: the Prior Labs API rejected the token. Please check the token in "
            f".env yourself (never in chat). Worker message: {result.get('message')}",
            status,
        )
    if status == "over_budget":
        raise TabPFNCheckpoint(f"Checkpoint 6: {result.get('message')}; nothing was sent.", status)
    if status == "quota":
        raise TabPFNCheckpoint(
            "The API refused the call for quota or rate reasons (the daily limit resets at "
            "00:00 UTC). Run the command again later: finished jobs are reused. "
            f"Worker message: {result.get('message')}",
            status,
        )
    if status != "ok":
        raise RuntimeError(f"TabPFN worker failed: {result.get('message')}")


_TRANSIENT = (
    "timeout",
    "timed out",
    "connection",
    "temporarily",
    "502",
    "503",
    "504",
    "readerror",
    "remoteprotocolerror",
)


def job_key(cfg: Config, X_ctx: pd.DataFrame, y_ctx: np.ndarray, X_score: pd.DataFrame) -> str:
    """Hash of everything that determines a job's output (and its cost)."""
    tcfg = cfg["tabpfn"]
    h = hashlib.sha256(
        json.dumps([tcfg["model_path"], tcfg["n_estimators"], cfg.seed]).encode("utf-8")
    )
    for obj in (X_ctx, pd.Series(np.asarray(y_ctx, dtype=np.int8)), X_score):
        h.update(pd.util.hash_pandas_object(obj, index=False).to_numpy().tobytes())
    return h.hexdigest()[:16]


def job_name(
    cfg: Config, label: str, X_ctx: pd.DataFrame, y_ctx: np.ndarray, X_score: pd.DataFrame
) -> str:
    return f"{label}__{job_key(cfg, X_ctx, y_ctx, X_score)}"


def finished(cfg: Config, name: str) -> tuple[np.ndarray, dict] | None:
    """P(fail) and the result of a finished job, or ``None`` (no API call is made)."""
    out = job_dir(cfg, name)
    if not ((out / "result.json").exists() and (out / "proba.parquet").exists()):
        return None
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    if result.get("status") != "ok":
        return None
    proba = pd.read_parquet(out / "proba.parquet")
    return proba["p_1"].to_numpy(dtype=np.float64), {**result, "reused": True}


def tokens_logged_today(cfg: Config, now: datetime | None = None) -> int:
    """Tokens this project has logged since 00:00 UTC today, over every mode's usage log.

    The Prior Labs daily limit counts all use of the account, so this is a lower bound.
    """
    today = (now or datetime.now(UTC)).date().isoformat()
    base = cfg.root / Path(cfg["paths"]["outputs"]).parts[0]
    total = 0
    for path in sorted(base.rglob("tabpfn_usage.csv")) if base.exists() else []:
        df = pd.read_csv(path, dtype={"timestamp": str})
        hit = df["timestamp"].fillna("").str.startswith(today)
        total += int(pd.to_numeric(df.loc[hit, "tokens"], errors="coerce").fillna(0).sum())
    return total


def score_job(
    cfg: Config,
    label: str,
    X_ctx: pd.DataFrame,
    y_ctx: np.ndarray,
    X_score: pd.DataFrame,
    name: str | None = None,
    **options: Any,
) -> tuple[np.ndarray, dict]:
    """Score ``X_score`` with ``(X_ctx, y_ctx)`` as the context: one fit and one predict call.

    Returns P(fail) per scored row and the worker's result. A finished identical job is reused.
    Network errors are retried, except after a predict call that may have been charged.
    """
    rcfg = cfg["tabpfn_runtime"]
    name = name or job_name(cfg, label, X_ctx, y_ctx, X_score)
    out = job_dir(cfg, name)
    hit = finished(cfg, name)
    if hit is not None:
        log.info("TabPFN job %s: reusing the finished result (no API call)", name)
        return hit
    _check_api_allowed(f"job {name}")
    write_job(
        cfg, name, X_ctx, y_ctx, X_score, daily_limit_tokens=rcfg["daily_limit_tokens"], **options
    )
    retries, wait = int(rcfg["retries"]), float(rcfg["retry_wait_s"])
    for attempt in range(retries + 1):
        result = run_worker(cfg, out)
        if result.get("calls"):
            append_usage(cfg, result)
        message = (result.get("message") or "").lower()
        transient = result.get("status") == "error" and any(t in message for t in _TRANSIENT)
        if transient and result.get("predict_started"):
            # the server may still charge a predict the client gave up on: retry only small
            # jobs that were measurably not charged, so a large call is never paid twice
            est = (result.get("estimate") or {}).get("tokens")
            small = est is not None and est <= int(rcfg.get("retry_max_tokens", 0))
            if result.get("tokens_used") != 0 or not small:
                raise TabPFNCheckpoint(
                    f"Checkpoint 6: job {name} failed during the predict call "
                    f"({result['message']}); tokens charged so far: "
                    f"{result.get('tokens_used', 'unknown')}. Not retried automatically, so "
                    "nothing is paid twice: check the usage page, then rerun.",
                    "charged_unknown",
                )
        if not transient or attempt == retries:
            break
        log.warning("TabPFN job %s: transient error, retry in %.0f s", name, wait * 2**attempt)
        time.sleep(wait * 2**attempt)
    raise_for_checkpoint(result, cfg["tabpfn"]["token_env"])
    proba = pd.read_parquet(out / "proba.parquet")
    checks = check_proba(proba, len(X_score))
    if not all(checks.values()):
        raise RuntimeError(f"TabPFN job {name} returned malformed probabilities: {checks}")
    return proba["p_1"].to_numpy(dtype=np.float64), {**result, "reused": False}


def quote_shapes(cfg: Config, shapes: list[dict], name: str = "quotes") -> tuple[list[dict], dict]:
    """Price ``shapes`` (train_rows, test_rows, n_estimators[, operation]), call by call.

    Free: only row and column counts are sent. Returns the quotes and the account usage.
    Inside ``api_blocked()`` the saved result of an earlier, identical request is returned
    instead (``ApiBlocked`` if there is none).
    """
    tcfg = cfg["tabpfn"]
    if _API_BLOCKED.get() is not None:
        saved = saved_quotes(cfg, shapes, name)
        if saved is not None:
            log.info("Price quotes %s: reusing the saved identical request (no API call)", name)
            return saved
        _check_api_allowed(f"price quote {name}")
    if not env_status(cfg.root, tcfg["token_env"])["token_set"]:
        raise TabPFNCheckpoint(
            f"Checkpoint 2: {tcfg['token_env']} is not set in .env. Please add it yourself.",
            "no_token",
        )
    out = ensure_dir(job_dir(cfg, name))
    (out / "result.json").unlink(missing_ok=True)
    job = {
        "name": name,
        "quote_only": True,
        "model_path": tcfg["model_path"],
        "model_version": model_version(tcfg["model_path"]),
        "n_features": len(FeatureSpec.from_config(cfg).features),
        "quotes": shapes,
        "api_url_env": tcfg["api_url_env"],
        "token_env": tcfg["token_env"],
    }
    write_json(job, out / "job.json")
    result = run_worker(cfg, out)
    raise_for_checkpoint(result, tcfg["token_env"])
    return result["quotes"], result.get("usage_before", {})


def saved_quotes(cfg: Config, shapes: list[dict], name: str) -> tuple[list[dict], dict] | None:
    """The quotes of an earlier successful request ``name`` for exactly ``shapes``, or ``None``."""
    path = job_dir(cfg, name) / "result.json"
    if not path.exists():
        return None
    result = json.loads(path.read_text(encoding="utf-8"))
    quotes = result.get("quotes") or []
    keys = ("train_rows", "test_rows", "n_estimators", "operation")
    same = len(quotes) == len(shapes) and all(
        all(q.get(k) == s[k] for k in keys if k in s) for q, s in zip(quotes, shapes, strict=True)
    )
    if result.get("status") != "ok" or not same:
        return None
    return quotes, result.get("usage_before", {})


def full_split_rows(cfg: Config) -> dict[str, int]:
    """Row counts of the full-data splits, from Parquet metadata (no data is read)."""
    import pyarrow.parquet as pq

    return {s: pq.ParquetFile(split_path(cfg, s, mode="full")).metadata.num_rows for s in SPLITS}


def quote_plan(cfg: Config) -> list[dict]:
    """The planned predict calls of Phases 7-10, priced per call (full-data sizes)."""
    tcfg, exp = cfg["tabpfn"], cfg["experiments"]
    rows = full_split_rows(cfg)
    n_train, n_est = rows["train"], tcfg["n_estimators"]
    sample = tcfg["eval_sample_rows"]
    both_val = rows["val_tune"] + rows["val_cal"]
    plan = [
        ("smoke-size check", 200, 50, n_est, "predict"),
        ("full_train context alone (1 row scored)", n_train, 1, n_est, "predict"),
        ("full_train -> val_tune", n_train, rows["val_tune"], n_est, "predict"),
        ("full_train -> val_cal", n_train, rows["val_cal"], n_est, "predict"),
        ("full_train -> val_cal (4 estimators)", n_train, rows["val_cal"], 4, "predict"),
        ("full_train -> test (all rows)", n_train, rows["test"], n_est, "predict"),
        ("full_train -> test sample", n_train, sample, n_est, "predict"),
        ("cached full_train -> val_tune + val_cal", n_train, both_val, n_est, "cache_predict"),
        ("cached full_train -> test (all rows)", n_train, rows["test"], n_est, "cache_predict"),
    ]
    plan += [
        (f"context {k:,} -> val_tune", k, rows["val_tune"], n_est, "predict")
        for k in tcfg["context_sizes"]
    ]
    plan += [
        (f"learning curve {k:,} -> test sample (per seed)", k, sample, n_est, "predict")
        for k in exp["learning_curve_sizes"]
    ]
    return [
        {
            "scenario": name,
            "train_rows": int(tr),
            "test_rows": int(te),
            "n_estimators": int(ne),
            "operation": op,
        }
        for name, tr, te, ne, op in plan
    ]


def quote_costs(cfg: Config) -> pd.DataFrame:
    """Price the plan with ``estimate_cost``: free, and only row and column counts are sent."""
    quotes, usage = quote_shapes(cfg, quote_plan(cfg))
    table = pd.DataFrame(quotes)
    table["tokens_per_1000_scored"] = table["tokens"] / table["test_rows"] * 1000
    write_json(
        {"usage": usage, "quotes": quotes, "date": datetime.now(UTC).isoformat()},
        cfg.outputs_dir / "tabpfn" / "cost_quotes.json",
    )
    return table


def run_smoke(cfg: Config) -> dict:
    """Phase 7, step 1: a tiny API call to confirm access (about 250 dev rows)."""
    tcfg, rcfg = cfg["tabpfn"], cfg["tabpfn_runtime"]
    if not env_status(cfg.root, tcfg["token_env"])["token_set"]:
        raise TabPFNCheckpoint(
            f"Checkpoint 2: {tcfg['token_env']} is not set in .env. Please add it yourself.",
            "no_token",
        )
    worker_python(cfg)

    target = cfg["targets"]["binary"]
    rng = np.random.default_rng(cfg.seed)
    train = load_split(cfg, "train")
    val = load_split(cfg, "val_tune")
    ctx = train.iloc[rng.choice(len(train), size=rcfg["smoke_context_rows"], replace=False)]
    score = val.iloc[rng.choice(len(val), size=rcfg["smoke_score_rows"], replace=False)]
    y_ctx = ctx[target].to_numpy(dtype=np.int8)
    if y_ctx.sum() < 2 or (1 - y_ctx).sum() < 2:
        raise ValueError("The smoke-test context needs at least two rows of each class")

    out = write_job(
        cfg,
        "smoke",
        get_model_inputs(ctx, cfg),
        y_ctx,
        get_model_inputs(score, cfg),
        allow_unknown_budget=True,  # a few hundred rows
    )
    log.info(
        "TabPFN smoke test: %d context rows (%d fails) from train, %d val_tune rows to score; "
        "model_path=%s, n_estimators=%d",
        len(ctx),
        int(y_ctx.sum()),
        len(score),
        tcfg["model_path"],
        tcfg["n_estimators"],
    )
    _check_api_allowed("smoke test")
    result = run_worker(cfg, out)
    if result.get("calls"):
        append_usage(cfg, result)
    raise_for_checkpoint(result, tcfg["token_env"])

    proba = pd.read_parquet(out / "proba.parquet")
    checks = check_proba(proba, len(score))
    summary = {
        "date": datetime.now(UTC).date().isoformat(),
        "status": result["status"],
        "model_path": tcfg["model_path"],
        "n_estimators": tcfg["n_estimators"],
        "random_state": cfg.seed,
        "versions": result.get("versions"),
        "context_rows": len(ctx),
        "context_fails": int(y_ctx.sum()),
        "scored_rows": len(score),
        "features": len(FeatureSpec.from_config(cfg).features),
        "calls": result["calls"],
        "estimate": result.get("estimate"),
        "budget_check": result.get("budget_check"),
        "usage_before": result.get("usage_before"),
        "usage_after": result.get("usage_after"),
        "tokens_used": result.get("tokens_used"),
        "p_fail_min": float(proba["p_1"].min()),
        "p_fail_max": float(proba["p_1"].max()),
        "checks": checks,
    }
    write_json(summary, cfg.outputs_dir / "tabpfn" / "smoke_result.json")
    if not all(checks.values()):
        raise RuntimeError(f"TabPFN smoke test returned malformed probabilities: {checks}")
    return summary
