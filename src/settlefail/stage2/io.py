"""Stage 2 inputs: the Stage 1 contract and the raw features, with the scope guard, the label
firewall and the day grouping.

- **Periods.** ``train`` (months 1-16) and ``val_tune`` (17-18) have features and labels but no
  Stage 1 scores; ``s2_tune`` (val_cal month 19), ``s2_holdout`` (val_cal month 20) and ``test``
  (21-24) come from the contract. Periods are cut by trade month (``month_idx``), as in Stage 1.
- **Scope guard (spec rule 4).** While ``stage2.scope`` is ``midterm``, ``load_period``,
  ``load_labels`` and every ``--period`` option refuse ``s2_holdout`` and ``test``. The only
  exception is ``check_label_files``, the Phase 0 structural check, which returns counts (rows,
  join status, inconsistent rows, overall fail rate) and never a frame.
- **Label firewall (spec rule 2).** ``load_period`` never returns ``failed``, ``fail_reason`` or
  ``scenario_mask``; ``assert_no_labels`` raises if a frame holds one. The engine and the
  baselines call it on every input.
- **Dev mode.** The first ``stage2.dev.days_per_period`` settlement days of each period.
- **Frozen Stage 1.** ``stage1_inputs.json`` holds a checksum of every contract file;
  ``verify_stage1_inputs`` stops a run when a contract file has changed.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from settlefail.config import Config
from settlefail.stage2.config import s2
from settlefail.utils.io import ensure_dir, read_json, sha256_file, write_json
from settlefail.utils.system import run_cmd

log = logging.getLogger(__name__)

LABEL_COLUMNS = ("failed", "fail_reason", "scenario_mask")
PERIODS = ("train", "val_tune", "s2_tune", "s2_holdout", "test")
CONTRACT_PERIODS = ("s2_tune", "s2_holdout", "test")
FINAL_ONLY = ("s2_holdout", "test")
CONTRACT_SPLITS = ("val_cal", "test")
REASON_PREFIX = "p_reason_"
SHAP_RANKS = (1, 2, 3)
TOL = 1e-6


class ScopeError(RuntimeError):
    """A period that the current ``stage2.scope`` does not allow."""


class LabelFirewallError(RuntimeError):
    """A label column reached code that must never read labels."""


class ContractChanged(RuntimeError):
    """A Stage 1 contract file differs from the checksum recorded in Phase 0."""


# --------------------------------------------------------------------------------------
# paths
# --------------------------------------------------------------------------------------
def contract_dir(cfg: Config) -> Path:
    return (cfg.root / s2(cfg)["inputs"]["contract_dir"]).resolve()


def features_dir(cfg: Config) -> Path:
    return (cfg.root / s2(cfg)["inputs"]["features_dir"]).resolve()


def out_dir(cfg: Config) -> Path:
    """``outputs/stage2`` (full) or ``outputs/dev/stage2`` (dev); git-ignored."""
    return ensure_dir(cfg.outputs_dir / "stage2")


def scores_file(cfg: Config, split: str) -> Path:
    return contract_dir(cfg) / f"scores_{split}.parquet"


def labels_file(cfg: Config, split: str) -> Path:
    return contract_dir(cfg) / f"labels_{split}.parquet"


def features_file(cfg: Config, split: str) -> Path:
    return features_dir(cfg) / f"{split}.parquet"


def contract_files(cfg: Config) -> list[Path]:
    files = [contract_dir(cfg) / "schema.json"]
    for split in CONTRACT_SPLITS:
        files += [scores_file(cfg, split), labels_file(cfg, split)]
    return files


def stage1_inputs_path(cfg: Config) -> Path:
    return out_dir(cfg) / "stage1_inputs.json"


# --------------------------------------------------------------------------------------
# scope guard and label firewall
# --------------------------------------------------------------------------------------
def scope(cfg: Config) -> str:
    return str(s2(cfg)["scope"])


def check_period(cfg: Config, period: str) -> None:
    """Raise ``ScopeError`` for an unknown period, or a final-only one in the mid-term scope."""
    if period not in PERIODS:
        raise ScopeError(f"Unknown period {period!r}; choose from {', '.join(PERIODS)}")
    if period in FINAL_ONLY and scope(cfg) == "midterm":
        raise ScopeError(
            f"Period {period!r} is reserved for the final (stage2.scope is 'midterm'): "
            "s2_holdout and test stay untouched until the full Stage 2 spec sets scope: final."
        )


def allowed_cli_periods(cfg: Config) -> tuple[str, ...]:
    """The periods a ``--period`` option accepts: ``s2_tune`` only in the mid-term scope."""
    return ("s2_tune",) if scope(cfg) == "midterm" else CONTRACT_PERIODS


def check_cli_period(cfg: Config, period: str) -> None:
    check_period(cfg, period)
    if period not in allowed_cli_periods(cfg):
        raise ScopeError(
            f"--period {period!r} is not allowed; choose from {', '.join(allowed_cli_periods(cfg))}"
        )


def assert_no_labels(df: pd.DataFrame, where: str = "decision code") -> None:
    """Raise ``LabelFirewallError`` if ``df`` holds a label column."""
    bad = [c for c in LABEL_COLUMNS if c in df.columns]
    if bad:
        raise LabelFirewallError(
            f"{where} received label columns {bad}: labels are evaluation only"
        )


# --------------------------------------------------------------------------------------
# periods
# --------------------------------------------------------------------------------------
def period_split(cfg: Config, period: str) -> tuple[str, tuple[int, int]]:
    """The Stage 1 split a period lives in, and its [first, last] trade months."""
    p = s2(cfg)["periods"]
    if period in ("train", "val_tune"):
        lo, hi = cfg["split"][f"{period}_months"]
        return period, (int(lo), int(hi))
    split = "test" if period == "test" else "val_cal"
    lo, hi = p[f"{period}_months"]
    return split, (int(lo), int(hi))


def day_col(cfg: Config) -> str:
    return str(s2(cfg)["periods"]["day_col"])


def feature_names(cfg: Config) -> list[str]:
    f = cfg["features"]
    return [*f["categorical"], *f["binary"], *f["numeric"]]


def _first_days(df: pd.DataFrame, col: str, n: int) -> pd.DataFrame:
    days = np.sort(df[col].dt.normalize().unique())[:n]
    return df[df[col].dt.normalize().isin(days)]


def _feature_frame(cfg: Config, split: str, months: tuple[int, int]) -> pd.DataFrame:
    """ids, dates, notional, the 20 features and ``month_idx`` of one split, cut to ``months``;
    never a label column."""
    cols = ["trade_id", "trade_date", "settle_date", "cpty_id", "notional", "month_idx"]
    cols += feature_names(cfg)
    df = pd.read_parquet(features_file(cfg, split), columns=cols)
    df = df[df["month_idx"].between(*months)]
    if cfg.mode == "dev":
        df = _first_days(df, day_col(cfg), int(s2(cfg)["dev"]["days_per_period"]))
    return df


def load_period(cfg: Config, period: str) -> pd.DataFrame:
    """Engine inputs of a period, sorted by settlement day and trade id: for the contract
    periods, the contract columns plus the 20 features; for train and val_tune, ids, dates,
    notional and the 20 features. Never a label column."""
    check_period(cfg, period)
    split, months = period_split(cfg, period)
    feats = _feature_frame(cfg, split, months)
    if period in CONTRACT_PERIODS:
        scores = pd.read_parquet(scores_file(cfg, split))
        shared = [c for c in scores.columns if c in feats.columns and c != "trade_id"]
        merged = scores.merge(
            feats, on="trade_id", how="inner", validate="one_to_one", suffixes=("", "__feat")
        )
        for c in shared:  # the contract's copy wins; the two must agree
            other = merged.pop(f"{c}__feat")
            if not (merged[c].astype(str).to_numpy() == other.astype(str).to_numpy()).all():
                raise ValueError(f"Contract column {c} disagrees with the raw features")
        df = merged
    else:
        df = feats
    df = df.sort_values([day_col(cfg), "trade_id"], kind="mergesort").reset_index(drop=True)
    assert_no_labels(df, "load_period")
    return df


def load_labels(cfg: Config, period: str, trade_ids: np.ndarray | None = None) -> pd.DataFrame:
    """The labels of a period (``trade_id``, ``failed``, ``fail_reason``, ``scenario_mask``),
    for rule validation, the multi-class baseline's training, simulation and evaluation only.

    With ``trade_ids`` the rows come back in that order (every id must be in the period)."""
    check_period(cfg, period)
    split, months = period_split(cfg, period)
    if trade_ids is None:
        trade_ids = load_period(cfg, period)["trade_id"].to_numpy()
    if period in CONTRACT_PERIODS:
        # only this period's rows are read: the labels of the other val_cal month (s2_holdout)
        # and of test are never materialised (checkpoint 2, D-058)
        wanted = np.asarray(trade_ids).tolist()
        lab = pd.read_parquet(labels_file(cfg, split), filters=[("trade_id", "in", wanted)])
    else:
        lab = pd.read_parquet(features_file(cfg, split), columns=["trade_id", *LABEL_COLUMNS])
    lab = lab.set_index("trade_id")
    missing = np.setdiff1d(trade_ids, lab.index.to_numpy())
    if missing.size:
        raise KeyError(f"{missing.size} trade ids are not in the {period} labels")
    out = lab.loc[trade_ids].reset_index()
    out["fail_reason"] = out["fail_reason"].astype("object")
    return out


def high_value_limit(cfg: Config, q: float | None = None) -> float:
    """Decision rule 1's limit: the q-quantile of train notional (train rows only; dev mode: the
    dev train days)."""
    q = float(s2(cfg)["escalation"]["high_value_notional_quantile"]) if q is None else float(q)
    split, months = period_split(cfg, "train")
    notional = _feature_frame(cfg, split, months)["notional"].to_numpy(dtype=np.float64)
    return float(np.quantile(notional, q))


def day_index(df: pd.DataFrame, col: str = "settle_date") -> tuple[np.ndarray, np.ndarray]:
    """Dense day code per row and the sorted unique days (datetime64[D])."""
    days = df[col].to_numpy().astype("datetime64[D]")
    uniq, codes = np.unique(days, return_inverse=True)
    return codes.astype(np.int32), uniq


def day_counts(df: pd.DataFrame, col: str = "settle_date") -> pd.DataFrame:
    """``n_day`` (all trades of the period) per settlement day."""
    codes, uniq = day_index(df, col)
    return pd.DataFrame({"day": uniq, "n_day": np.bincount(codes, minlength=len(uniq))})


# --------------------------------------------------------------------------------------
# frozen Stage 1 inputs
# --------------------------------------------------------------------------------------
def _git(cfg: Config, *args: str) -> str | None:
    return run_cmd(["git", *args], cwd=cfg.root)


def git_porcelain(cfg: Config) -> list[str]:
    out = _git(cfg, "status", "--porcelain", "--untracked-files=all")
    return [line for line in (out or "").splitlines() if line.strip()]


def tag_commit(cfg: Config, tag: str) -> str | None:
    return _git(cfg, "rev-parse", "--verify", "--quiet", f"{tag}^{{commit}}")


def commit_time(cfg: Config, rev: str) -> datetime | None:
    out = _git(cfg, "show", "-s", "--format=%cI", rev)
    return datetime.fromisoformat(out.strip()) if out else None


def contract_metadata(path: Path) -> dict:
    import pyarrow.parquet as pq

    meta = pq.read_schema(path).metadata or {}
    raw = meta.get(b"settlefail")
    if raw is None:
        return {}
    import json

    return json.loads(raw.decode("utf-8"))


def stage1_inputs_record(cfg: Config) -> dict:
    """Checksums of every contract file plus the Stage 1 commits they come from."""
    files = contract_files(cfg)
    meta = contract_metadata(scores_file(cfg, "val_cal"))
    tags = {t: tag_commit(cfg, t) for t in ("stage1-freeze", "stage1-v1.0", "stage1-v1.1")}
    return {
        "written": datetime.now(UTC).isoformat(timespec="seconds"),
        "contract_version": meta.get("contract_version"),
        "stage1_commit_of_contract": meta.get("git_hash"),
        "stage1_contract_written_on_dirty_tree": meta.get("git_dirty"),
        "stage1_tags": tags,
        "files": {
            p.relative_to(cfg.root).as_posix(): {
                "sha256": sha256_file(p),
                "bytes": p.stat().st_size,
            }
            for p in files
        },
    }


def write_stage1_inputs(cfg: Config) -> Path:
    path = stage1_inputs_path(cfg)
    write_json(stage1_inputs_record(cfg), path)
    return path


def verify_stage1_inputs(cfg: Config) -> dict:
    """Stop (``ContractChanged``) when a contract file differs from ``stage1_inputs.json``."""
    path = stage1_inputs_path(cfg)
    if not path.exists():
        raise ContractChanged(f"{path} not found: run `stage2-check` first (Phase 0)")
    rec = read_json(path)
    for rel, fp in rec["files"].items():
        p = cfg.root / rel
        if not p.exists() or sha256_file(p) != fp["sha256"]:
            raise ContractChanged(
                f"Stage 1 contract file {rel} changed since stage2-check: Stage 1 is frozen "
                "(spec rule 1). Stop and ask the student (checkpoint 1)."
            )
    return rec


def input_fingerprints(cfg: Config) -> list[Path]:
    """Every input file of a Stage 2 run that reads the contract (for the run manifest)."""
    return [*contract_files(cfg), features_file(cfg, "val_cal"), stage1_inputs_path(cfg)]


# --------------------------------------------------------------------------------------
# Phase 0 checks
# --------------------------------------------------------------------------------------
def _row(check: str, split: str, ok: bool | None, value, expected="", detail="") -> dict:
    status = "INFO" if ok is None else ("PASS" if ok else "FAIL")
    return {
        "check": check,
        "split": split,
        "status": status,
        "value": value,
        "expected": expected,
        "detail": detail,
    }


def stage1_state(cfg: Config, structural_labels: bool = True) -> list[dict]:
    """Checkpoint 1 conditions: clean tree, tags, lock, contract files, contract schema."""
    from settlefail.evaluation import stage2 as contract

    rows = []
    dirty = git_porcelain(cfg)
    rows.append(
        _row(
            "working tree clean",
            "",
            not dirty,
            len(dirty),
            0,
            "; ".join(dirty[:20]) or "nothing to commit",
        )
    )
    for tag in ("stage1-freeze", "stage1-v1.0"):
        c = tag_commit(cfg, tag)
        rows.append(_row(f"tag {tag}", "", c is not None, (c or "missing")[:12]))
    lock = cfg.root / "outputs" / "TEST_EVALUATED.lock"
    status = read_json(lock).get("status") if lock.exists() else "missing"
    rows.append(_row("outputs/TEST_EVALUATED.lock", "", status == "complete", status, "complete"))
    files = contract_files(cfg)
    missing = [p.name for p in files if not p.exists()]
    rows.append(_row("contract files exist", "", not missing, len(files) - len(missing), len(files),
                     ", ".join(missing)))  # fmt: skip
    if missing:
        return rows
    v10 = commit_time(cfg, "stage1-v1.0")
    newest = max(datetime.fromtimestamp(p.stat().st_mtime, UTC) for p in files)
    rows.append(
        _row(
            "contract files unchanged since stage1-v1.0",
            "",
            v10 is not None and newest <= v10,
            newest.isoformat(timespec="seconds"),
            f"<= {v10.isoformat() if v10 else '?'}",
            "newest file time vs the stage1-v1.0 commit (the outputs folder is git-ignored); "
            "from now on the checksums in stage1_inputs.json are the reference",
        )
    )
    if not structural_labels:  # validate_contract opens every label file (D-058)
        rows.append(_row("contract schema (Stage 1 validate_contract)", "", None, "skipped", "",
                         "after stage2-prereg: the label files are not opened again; the "
                         "checksums in stage1_inputs.json show the files are the validated ones"))  # fmt: skip
        return rows
    full = cfg if cfg.mode == "full" else _with_outputs(cfg, "outputs")
    problems = contract.validate_contract(full)
    rows.append(_row("contract schema (Stage 1 validate_contract)", "", not problems,
                     len(problems), 0, "; ".join(problems)))  # fmt: skip
    return rows


def _with_outputs(cfg: Config, outputs: str) -> Config:
    data = cfg.to_dict()
    data["paths"]["outputs"] = outputs
    return Config(data, source=cfg.source, root=cfg.root)


def check_scores(cfg: Config) -> list[dict]:
    """Probabilities, reason sums, SHAP names and the join with the raw features."""
    feats = set(feature_names(cfg))
    rows = []
    for split in CONTRACT_SPLITS:
        s = pd.read_parquet(scores_file(cfg, split))
        pcols = [c for c in s.columns if c.startswith("p_fail_")]
        bad = {c: int(((s[c] < 0) | (s[c] > 1)).sum()) for c in pcols}
        rows.append(_row("every p_fail_* in [0, 1]", split, not any(bad.values()), sum(bad.values()),
                         0, ", ".join(pcols)))  # fmt: skip
        nulls = int(s["p_fail_final"].isna().sum())
        rows.append(_row("p_fail_final non-null", split, nulls == 0, nulls, 0))
        rcols = [c for c in s.columns if c.startswith(REASON_PREFIX)]
        dev = float((s[rcols].sum(axis=1) - 1).abs().max())
        rows.append(_row("p_reason_* sum to 1 (+-1e-6)", split, len(rcols) == 4 and dev <= TOL,
                         f"{dev:.2e}", "<= 1e-06", ", ".join(rcols)))  # fmt: skip
        scols = [f"shap_top{r}_{k}" for r in SHAP_RANKS for k in ("feature", "value", "contrib")]
        absent = [c for c in scols if c not in s.columns]
        names = set()
        for r in SHAP_RANKS:
            if f"shap_top{r}_feature" in s.columns:
                names |= set(s[f"shap_top{r}_feature"].astype(str).unique())
        unknown = sorted(names - feats)
        rows.append(_row("SHAP columns present, features among the 20", split,
                         not absent and not unknown, len(names), "<= 20",
                         "; ".join([*absent, *unknown]) or ", ".join(sorted(names))))  # fmt: skip
        ids = pd.read_parquet(features_file(cfg, split), columns=["trade_id"])["trade_id"]
        joined = int(np.isin(s["trade_id"], ids).sum())
        ok = s["trade_id"].is_unique and ids.is_unique and joined == len(s) == len(ids)
        rows.append(_row("one-to-one join with data/processed/full", split, ok, joined,
                         f"{len(s)} scores, {len(ids)} feature rows"))  # fmt: skip
    return rows


def check_label_files(cfg: Config) -> dict[str, dict]:
    """Phase 0 structural label check (counts only): the labels join one-to-one with the
    scores, ``fail_reason`` is null exactly when ``failed = 0``, and the rows and the overall
    fail rate of each split. This is the only place that opens the test labels in the mid-term
    scope, and it returns counts, never rows."""
    out: dict[str, dict] = {}
    for split in CONTRACT_SPLITS:
        lab = pd.read_parquet(
            labels_file(cfg, split), columns=["trade_id", "failed", "fail_reason"]
        )
        ids = pd.read_parquet(scores_file(cfg, split), columns=["trade_id"])["trade_id"]
        aligned = bool(
            lab["trade_id"].is_unique
            and len(lab) == len(ids)
            and np.array_equal(np.sort(lab["trade_id"]), np.sort(ids))
        )
        inconsistent = int((lab["fail_reason"].notna() != (lab["failed"] == 1)).sum())
        out[split] = {
            "rows": len(lab),
            "fails": int(lab["failed"].sum()),
            "fail_rate": float(lab["failed"].mean()),
            "joins_one_to_one": aligned,
            "inconsistent_rows": inconsistent,
        }
        del lab
    return out


def check_labels(cfg: Config) -> list[dict]:
    summary = pd.read_csv(cfg.root / "reports" / "tables" / "split_summary.csv").set_index("split")
    rows = []
    for split, c in check_label_files(cfg).items():
        rows.append(_row("labels join one-to-one with the scores", split, c["joins_one_to_one"],
                         c["rows"]))  # fmt: skip
        rows.append(_row("fail_reason null iff failed = 0", split, c["inconsistent_rows"] == 0,
                         c["inconsistent_rows"], 0, "inconsistent rows"))  # fmt: skip
        exp_rows, exp_rate = int(summary.loc[split, "rows"]), float(summary.loc[split, "fail_rate"])
        rows.append(_row("rows match split_summary.csv", split, c["rows"] == exp_rows, c["rows"],
                         exp_rows))  # fmt: skip
        rows.append(_row("fail rate matches split_summary.csv", split,
                         abs(c["fail_rate"] - exp_rate) < 5e-5, round(c["fail_rate"], 6), exp_rate,
                         "split_summary.csv rounds to 4 decimals"))  # fmt: skip
    return rows


def period_profile(cfg: Config, period: str = "s2_tune") -> dict:
    """Rows, days, fail rate and reason mix of a period (reported next to every result)."""
    df = load_period(cfg, period)
    lab = load_labels(cfg, period, df["trade_id"].to_numpy())
    reasons = list(cfg["targets"]["reason_classes"])
    fails = lab[lab["failed"] == 1]
    counts = day_counts(df, day_col(cfg))
    return {
        "period": period,
        "mode": cfg.mode,
        "rows": len(df),
        "days": len(counts),
        "first_day": str(counts["day"].min()),
        "last_day": str(counts["day"].max()),
        "n_day_min": int(counts["n_day"].min()),
        "n_day_median": float(counts["n_day"].median()),
        "n_day_max": int(counts["n_day"].max()),
        "fails": len(fails),
        "fail_rate": float(lab["failed"].mean()),
        "reason_share": {r: float((fails["fail_reason"] == r).mean()) for r in reasons},
        "mean_p_fail_final": float(df["p_fail_final"].mean()),
    }


def flagged_threshold(cfg: Config) -> dict:
    """Stage 1's F1-maximising threshold for ``p_fail_final`` (the routed score)."""
    rule = str(s2(cfg)["flagged_threshold"])
    routing = read_json(cfg.root / "outputs" / "models" / "routing.json")
    thr = routing.get("thresholds", {}).get(rule)
    if thr is None:
        raise KeyError(f"outputs/models/routing.json has no {rule} threshold for p_fail_final")
    return {
        "rule": rule,
        "threshold": float(thr),
        "source": "outputs/models/routing.json (thresholds.f1_max: the routed score = "
        "p_fail_final, chosen on the out-of-fold calibrated val_cal scores, Phase 8)",
    }


def shift_rates(cfg: Config) -> list[dict]:
    """The D-039 fail rates and ROC-AUCs, re-read from the Stage 1 tables (not recomputed)."""
    t = cfg.root / "reports" / "tables"
    split = pd.read_csv(t / "split_summary.csv").set_index("split")
    val = pd.read_csv(t / "evaluate_val_cal_full_metrics.csv")
    test = pd.read_csv(t / "final_test_full_metrics.csv")
    month = pd.read_csv(t / "final_test_by_month.csv")
    month = month[month["scope"] == "all trades, calibrated scores"]
    month = month[["month_idx", "rows", "fails"]].drop_duplicates().set_index("month_idx")

    def auc(df: pd.DataFrame) -> float:
        return float(
            df[(df["model"] == "routed") & (df["metric"] == "roc_auc")]["estimate"].iloc[0]
        )

    m2223 = month.loc[[22, 23]]
    rate2223 = float(m2223["fails"].sum() / m2223["rows"].sum())
    return [
        _row("fail rate (D-039)", "val_cal", None, float(split.loc["val_cal", "fail_rate"]), 0.0231,
             "reports/tables/split_summary.csv"),
        _row("ROC-AUC, routed (D-039)", "val_cal", None, auc(val), 0.851,
             "reports/tables/evaluate_val_cal_full_metrics.csv"),
        _row("fail rate (D-039)", "test", None, float(split.loc["test", "fail_rate"]), 0.0447,
             "reports/tables/split_summary.csv"),
        _row("ROC-AUC, routed (D-039)", "test", None, auc(test), 0.863,
             "reports/tables/final_test_full_metrics.csv"),
        _row("fail rate, months 22-23 (D-039)", "test", None, round(rate2223, 4), "about 0.057",
             "reports/tables/final_test_by_month.csv (all trades)"),
    ]  # fmt: skip


def input_check(cfg: Config, structural_labels: bool = True) -> tuple[pd.DataFrame, dict]:
    """Every Phase 0 check as one table, plus the s2_tune profile and the flagged threshold.

    ``structural_labels=False`` (every run after the ``stage2-prereg`` tag) skips the checks that
    open the val_cal and test label files (D-058); the checksums still cover those files."""
    rows = stage1_state(cfg, structural_labels)
    if all(r["status"] != "FAIL" for r in rows if r["check"] == "contract files exist"):
        rows += check_scores(cfg)
        if structural_labels:
            rows += check_labels(cfg)
        rows += shift_rates(cfg)
    prof = period_profile(cfg, "s2_tune")
    rows.append(_row("rows / settlement days", "s2_tune", None, f"{prof['rows']} / {prof['days']}"))
    rows.append(_row("fail rate", "s2_tune", None, round(prof["fail_rate"], 6)))
    for r, share in prof["reason_share"].items():
        rows.append(_row(f"reason share among fails: {r}", "s2_tune", None, round(share, 4)))
    thr = flagged_threshold(cfg)
    rows.append(_row("flagged threshold (F1-max, p_fail_final)", "val_cal", None,
                     round(thr["threshold"], 6), "", thr["source"]))  # fmt: skip
    return pd.DataFrame(rows), {"s2_tune": prof, "flagged_threshold": thr}
