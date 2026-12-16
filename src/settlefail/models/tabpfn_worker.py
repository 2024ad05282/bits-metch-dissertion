"""Worker for Prior Labs API calls. It runs inside ``.venv-tabpfn`` (decisions.md D-028).

Usage (started by ``settlefail.models.tabpfn``, never by hand)::

    .venv-tabpfn/Scripts/python -I src/settlefail/models/tabpfn_worker.py <job_dir>

The main environment writes ``job.json``, ``X_ctx.parquet``, ``y_ctx.parquet`` and
``X_score.parquet`` (model inputs from ``get_model_inputs()`` only) into ``job_dir``. The worker
calls the API and writes ``proba.parquet`` and ``result.json`` back.

Secrets: the token is read from ``.env`` with ``load_dotenv`` and passed to
``set_access_token``. It is never printed, logged or written, and it is removed from every
error message. ``result.json`` records only whether an API-URL override was set, never its value.

Only the standard library is imported at module level, so the main environment can import
this file for tests; pandas, python-dotenv and tabpfn-client are imported inside ``main``.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]

EXIT_OK = 0
EXIT_ERROR = 2
EXIT_NO_TOKEN = 3
EXIT_AUTH = 4
EXIT_BUDGET = 5

_USAGE_RE = re.compile(r"used\s+(\d+)\s+of the allowed limit of\s+(\d+|Unlimited)", re.I)
_QUOTA_HINTS = ("429", "too many requests", "quota", "usage limit", "budget exceeded")
_AUTH_HINTS = (
    "401",
    "403",
    "unauthor",
    "forbidden",
    "authenticat",
    "invalid token",
    "access token",
)


def parse_usage(text: str) -> dict[str, int | None]:
    """Parse ``get_api_usage()`` text into ``used`` and ``limit`` (``None`` = unlimited)."""
    m = _USAGE_RE.search(text or "")
    if not m:
        return {"used": None, "limit": None}
    limit = None if m.group(2).lower() == "unlimited" else int(m.group(2))
    return {"used": int(m.group(1)), "limit": limit}


def redact(text: str, secret: str) -> str:
    """Remove ``secret`` from ``text``."""
    return text.replace(secret, "***") if secret else text


def looks_like_auth_error(message: str) -> bool:
    low = message.lower()
    return any(h in low for h in _AUTH_HINTS)


def budget_ok(estimate: int | None, usage: dict[str, int | None], fraction: float) -> bool | None:
    """Whether the estimated tokens stay within ``fraction`` of the remaining quota.

    ``None`` means unknown (no estimate, or the usage text could not be parsed).
    """
    if estimate is None or usage["used"] is None:
        return None
    if usage["limit"] is None:  # unlimited plan
        return True
    remaining = max(usage["limit"] - usage["used"], 0)
    return estimate <= fraction * remaining


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


CACHED_MAX_TEST_ROWS = 10_000  # tabpfn-client 0.11.2: CACHED_FIT_MAX_TEST_ROWS
FALLBACK_ROW_PAIRS = 250_000 * 1_000_000  # tabpfn-client 0.11.2 fallback when unknown


def rows_per_call(limits: dict | None, n_cols: int, train_rows: int, cached: bool) -> int:
    """Most rows the client scores in one API call (mirrors tabpfn-client 0.11.2).

    The client splits a prediction into calls of at most this many rows, and every call is
    billed separately, context included.
    """
    if limits is None:
        rows = FALLBACK_ROW_PAIRS // max(train_rows, 1)
    else:
        rows = min(
            limits["test_set_max_rows"],
            limits["predict_row_pairs_budget"] // max(train_rows, 1),
            limits["test_set_max_cells"] // max(n_cols, 1),
        )
    if cached:
        rows = min(rows, CACHED_MAX_TEST_ROWS)
    return max(int(rows), 1)


def _quotes(job: dict[str, Any], result: dict[str, Any], finish: Any, token: str) -> int:
    """Price planned predictions with ``estimate_cost``, call by call.

    Only row and column counts are sent (zero-memory placeholder arrays): no data is uploaded
    and no quota is used. Each prediction is split into calls as the client would split it,
    and each call is priced on its own.
    """
    import numpy as np
    from tabpfn_client import estimate_cost, get_api_usage

    usage = get_api_usage()
    result["usage_before"] = parse_usage(usage)
    result["usage_before_text"] = redact(usage, token)
    limits = None
    try:
        from tabpfn_client.estimator import _limit_for_model_path

        lim = _limit_for_model_path(job["model_path"])
        limits = lim.model_dump() if lim is not None else None
    except Exception as exc:  # private helper: fall back to the client's default budget
        result["limits_error"] = redact(f"{type(exc).__name__}: {exc}", token)[:500]
    result["limits"] = limits
    n_cols = job["n_features"]
    memo: dict[tuple, int] = {}

    def price(train_rows: int, test_rows: int, n_est: int, op: str) -> int:
        key = (train_rows, test_rows, n_est, op)
        if key not in memo:
            est = estimate_cost(
                np.broadcast_to(np.uint8(0), (train_rows, n_cols)),
                np.broadcast_to(np.uint8(0), (test_rows, n_cols)),
                model_version=job["model_version"],
                operation=op,
                n_estimators=n_est,
            )
            memo[key] = int(est.estimated_cost)
        return memo[key]

    quotes = []
    for q in job["quotes"]:
        op = q.get("operation", "predict")
        tr, te, ne = q["train_rows"], q["test_rows"], q["n_estimators"]
        rpc = rows_per_call(limits, n_cols, tr, op == "cache_predict")
        n_full, last = divmod(te, rpc)
        tokens = n_full * price(tr, rpc, ne, op) if n_full else 0
        tokens += price(tr, last, ne, op) if last else 0
        per_estimator = None
        if limits is not None:
            per_estimator = min(tr, limits["train_set_max_cells"] // n_cols)
        quotes.append(
            {
                **q,
                "rows_per_call": rpc,
                "calls": n_full + (1 if last else 0),
                "context_rows_per_estimator": per_estimator,
                "tokens_one_operation": price(tr, te, ne, op),
                "tokens": tokens,
            }
        )
    return finish("ok", EXIT_OK, quotes=quotes)


def _usage_after_failure(result: dict[str, Any], token: str) -> None:
    """Best effort after a failed predict: did the server charge it? (``tokens_used``)."""
    try:
        from tabpfn_client import get_api_usage

        text = get_api_usage()
        result["usage_after"] = parse_usage(text)
        result["usage_after_text"] = redact(text, token)
        before = result.get("usage_before", {}).get("used")
        if before is not None and result["usage_after"]["used"] is not None:
            result["tokens_used"] = result["usage_after"]["used"] - before
    except Exception as exc:  # the usage check itself failed: charge unknown
        result["usage_after_error"] = redact(f"{type(exc).__name__}: {exc}", token)[:500]


def main(argv: list[str]) -> int:
    job_dir = Path(argv[1])
    job: dict[str, Any] = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
    result: dict[str, Any] = {"job": job["name"], "started_at": _now(), "calls": []}

    def finish(status: str, code: int, **extra: Any) -> int:
        result.update(status=status, finished_at=_now(), **extra)
        (job_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return code

    os.environ["TABPFN_DISABLE_TELEMETRY"] = "1"
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
    url_env = job["api_url_env"]
    if not os.environ.get(url_env, "").strip():
        os.environ.pop(url_env, None)  # empty value: let the client use its default host
    result["api_url_override"] = url_env in os.environ
    token = os.environ.get(job["token_env"], "").strip()
    if not token:
        return finish("no_token", EXIT_NO_TOKEN, message=f"{job['token_env']} is not set")

    try:
        from importlib.metadata import version

        import pandas as pd
        from tabpfn_client import (
            TabPFNClassifier,
            estimate_cost,
            get_api_usage,
            set_access_token,
        )

        result["versions"] = {
            p: version(p) for p in ("tabpfn-client", "tabpfn-common-utils", "pandas", "pyarrow")
        }
        set_access_token(token)
        if job.get("quote_only"):
            return _quotes(job, result, finish, token)
        X_ctx = pd.read_parquet(job_dir / "X_ctx.parquet")
        y_ctx = pd.read_parquet(job_dir / "y_ctx.parquet")["y"]
        X_score = pd.read_parquet(job_dir / "X_score.parquet")

        usage_before = get_api_usage()
        result["usage_before"] = parse_usage(usage_before)
        result["usage_before_text"] = redact(usage_before, token)

        estimate = None
        try:
            t0 = time.perf_counter()
            est = estimate_cost(
                X_ctx,
                X_score,
                model_version=job["model_version"],
                operation="predict",
                n_estimators=job["n_estimators"],
            )
            estimate = int(est.estimated_cost)
            result["estimate"] = {
                "tokens": estimate,
                "pricing_version": str(est.pricing_version),
                "inputs": json.loads(json.dumps(est.inputs, default=str)),
                "seconds": round(time.perf_counter() - t0, 3),
            }
        except Exception as exc:  # the quote endpoint is optional for tiny jobs
            result["estimate"] = {"error": redact(f"{type(exc).__name__}: {exc}", token)[:500]}

        verdict = budget_ok(estimate, result["usage_before"], job["quota_ask_fraction"])
        result["budget_check"] = {True: "ok", False: "over", None: "unknown"}[verdict]
        if verdict is False:
            return finish("over_budget", EXIT_BUDGET, message="estimate above the quota share")
        if verdict is None and not job.get("allow_unknown_budget", False):
            return finish("over_budget", EXIT_BUDGET, message="budget unknown; job not small")
        daily = job.get("daily_limit_tokens")
        if daily and estimate is not None and estimate > daily:
            return finish(
                "over_budget",
                EXIT_BUDGET,
                message=f"one call needs {estimate:,} tokens, above the daily limit of {daily:,}",
            )

        clf = TabPFNClassifier(
            model_path=job["model_path"],
            n_estimators=job["n_estimators"],
            random_state=job["random_state"],
            categorical_features_indices=job["categorical_indices"],
        )
        t0 = time.perf_counter()
        clf.fit(X_ctx, y_ctx)
        result["calls"].append(
            {"call": "fit", "rows": len(X_ctx), "features": X_ctx.shape[1],
             "seconds": round(time.perf_counter() - t0, 3), "at": _now()}
        )  # fmt: skip
        result["predict_started"] = True  # from here on the server may charge the call
        t0 = time.perf_counter()
        try:
            proba = clf.predict_proba(X_score)
        except Exception:
            result["calls"].append(
                {"call": "predict_failed", "rows": len(X_score), "features": X_score.shape[1],
                 "seconds": round(time.perf_counter() - t0, 3), "at": _now()}
            )  # fmt: skip
            raise
        result["calls"].append(
            {"call": "predict", "rows": len(X_score), "features": X_score.shape[1],
             "seconds": round(time.perf_counter() - t0, 3), "at": _now()}
        )  # fmt: skip
        classes = [int(c) for c in clf.classes_]
        pd.DataFrame(proba, columns=[f"p_{c}" for c in classes]).to_parquet(
            job_dir / "proba.parquet", index=False
        )
        usage_after = get_api_usage()
        result["usage_after"] = parse_usage(usage_after)
        result["usage_after_text"] = redact(usage_after, token)
        if result["usage_before"]["used"] is not None and result["usage_after"]["used"] is not None:
            result["tokens_used"] = result["usage_after"]["used"] - result["usage_before"]["used"]
        return finish("ok", EXIT_OK, classes=classes)
    except Exception as exc:
        message = redact(f"{type(exc).__name__}: {exc}", token)[:2000]
        if result.get("predict_started"):
            _usage_after_failure(result, token)
        if any(h in message.lower() for h in _QUOTA_HINTS):
            return finish("quota", EXIT_BUDGET, message=message)
        if looks_like_auth_error(message):
            return finish("auth_failed", EXIT_AUTH, message=message)
        return finish("error", EXIT_ERROR, message=message)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
