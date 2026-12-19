"""Validation of the pre-registered evidence rules on train (reads train and val_tune labels).

For each rule (spec Phase 2, step 3), on all train rows:

- support: trades where it fires, and failed trades where it fires;
- the fail rate when it fires vs when it does not, and the fail-rate lift;
- cause precision: among failed trades where it fires, the share whose ``fail_reason`` is the
  rule's cause, with a Wilson 95% CI (``statsmodels`` ``proportion_confint``, ``wilson``);
- the cause's base share among all fails, and the lift of the CI lower bound over it;
- cause coverage: the share of that cause's fails where the rule fires;
- a chi-square test of rule firing x ``fail_reason`` among failed trades (2 x 4 table) with
  Cramér's V, and Holm correction across the rules.

A rule is kept only if all the pre-registered keep criteria hold. val_tune gets the same table
for stability only: rules are never re-selected from it. The kept rules, with their resolved
thresholds, are saved to ``rules_kept.json``; the engine reads only that file.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

from settlefail.audit.stats_tests import chi2_cramers_v, holm
from settlefail.config import Config
from settlefail.stage2 import io
from settlefail.stage2 import rules as R
from settlefail.stage2.config import s2
from settlefail.utils.io import read_json, write_json

log = logging.getLogger(__name__)


def wilson(k, n, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Wilson CI; NaN where n = 0."""
    k = np.asarray(k, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    lo, hi = proportion_confint(k, np.where(n > 0, n, 1), alpha=alpha, method="wilson")
    return np.where(n > 0, lo, np.nan), np.where(n > 0, hi, np.nan)


def rule_metrics(
    fires: pd.DataFrame,
    labels: pd.DataFrame,
    rules: list[R.Rule],
    reasons: list[str],
    alpha: float = 0.05,
    B: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    """One row per rule with the metrics of the module docstring (no keep decision).

    Cramér's V gets a bootstrap CI (``B`` multinomial resamples of the 2 x 4 table)."""
    failed = labels["failed"].to_numpy() == 1
    reason = labels["fail_reason"].astype(object).to_numpy()
    n, n_fail = len(failed), int(failed.sum())
    cause_fails = {r: int((reason == r).sum()) for r in reasons}
    rows = []
    for rule in rules:
        f = fires[rule.id].to_numpy(dtype=bool)
        n_fired, fails_fired = int(f.sum()), int((f & failed).sum())
        n_not, fails_not = n - n_fired, n_fail - fails_fired
        hits = int((f & (reason == rule.cause)).sum())
        table = np.array(
            [[int((f & (reason == r)).sum()) for r in reasons],
             [int((~f & (reason == r)).sum()) for r in reasons]]
        )  # fmt: skip
        if 0 < fails_fired < n_fail and (table.sum(axis=0) > 0).sum() > 1:
            t = chi2_cramers_v(table, B=B, seed=seed, ci=1 - alpha)
        else:
            t = {"chi2": np.nan, "dof": 0, "p": np.nan, "cramers_v": np.nan,
                 "v_lo": np.nan, "v_hi": np.nan}  # fmt: skip
        fr_f = fails_fired / n_fired if n_fired else np.nan
        fr_n = fails_not / n_not if n_not else np.nan
        prec = hits / fails_fired if fails_fired else np.nan
        lo, hi = wilson(hits, fails_fired, alpha)
        base = cause_fails[rule.cause] / n_fail if n_fail else np.nan
        rows.append(
            {
                "id": rule.id,
                "cause": rule.cause,
                "condition": rule.text(),
                "trades_fired": n_fired,
                "share_fired": n_fired / n if n else np.nan,
                "fails_fired": fails_fired,
                "fail_rate_fired": fr_f,
                "fail_rate_not_fired": fr_n,
                "fail_rate_lift": fr_f / fr_n if fr_n else np.nan,
                "cause_hits": hits,
                "precision": prec,
                "precision_lo": float(lo),
                "precision_hi": float(hi),
                "base_share": base,
                "lift_lower": float(lo) / base if base else np.nan,
                "coverage": hits / cause_fails[rule.cause] if cause_fails[rule.cause] else np.nan,
                "chi2": t["chi2"],
                "dof": t["dof"],
                "cramers_v": t["cramers_v"],
                "cramers_v_lo": t["v_lo"],
                "cramers_v_hi": t["v_hi"],
                "p": t["p"],
            }
        )
    out = pd.DataFrame(rows)
    ok = out["p"].notna().to_numpy()
    out["p_holm"] = np.nan
    if ok.any():
        out.loc[ok, "p_holm"] = holm(out.loc[ok, "p"].to_numpy(), alpha)[0]
    return out


def apply_keep(table: pd.DataFrame, keep: dict) -> pd.DataFrame:
    """Add the three pre-registered criteria and the keep decision."""
    out = table.copy()
    out["crit_fired_fails"] = out["fails_fired"] >= keep["min_fired_fails"]
    out["crit_precision_lower"] = out["precision_lo"].fillna(-1) >= keep["min_precision_lower"]
    out["crit_lift_lower"] = out["lift_lower"].fillna(-1) >= keep["min_lift_lower"]
    out["kept"] = out[["crit_fired_fails", "crit_precision_lower", "crit_lift_lower"]].all(axis=1)
    return out


def cofire_matrix(fires: pd.DataFrame) -> pd.DataFrame:
    """Share of the row column's firings on which the column's flag also fires (all trades)."""
    m = fires.to_numpy(dtype=np.float64)
    both = m.T @ m
    n = np.diag(both).copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(n[:, None] > 0, both / np.where(n > 0, n, 1)[:, None], np.nan)
    return pd.DataFrame(share, index=fires.columns, columns=fires.columns)


def cause_fires(fires: pd.DataFrame, rules: list[R.Rule], reasons: list[str]) -> pd.DataFrame:
    """Per cause: whether any of the given rules for that cause fires."""
    out = {}
    for c in reasons:
        ids = [r.id for r in rules if r.cause == c]
        out[c] = fires[ids].any(axis=1).to_numpy() if ids else np.zeros(len(fires), bool)
    return pd.DataFrame(out, index=fires.index)


def coverage_table(
    fires: pd.DataFrame, labels: pd.DataFrame, kept: list[R.Rule], reasons: list[str]
) -> pd.DataFrame:
    """Each cause's coverage by the kept set, and the fails no kept rule explains."""
    failed = labels["failed"].to_numpy() == 1
    reason = labels["fail_reason"].astype(object).to_numpy()
    cf = cause_fires(fires, kept, reasons)
    any_kept = cf.any(axis=1).to_numpy()
    rows = []
    for c in reasons:
        mask = reason == c
        k = int((cf[c].to_numpy() & mask).sum())
        lo, hi = wilson(k, mask.sum())
        rows.append(
            {
                "cause": c,
                "kept_rules": ", ".join(r.id for r in kept if r.cause == c) or "none",
                "cause_fails": int(mask.sum()),
                "covered_by_own_kept_rules": k,
                "coverage": k / mask.sum() if mask.sum() else np.nan,
                "coverage_lo": float(lo),
                "coverage_hi": float(hi),
            }
        )
    k = int((~any_kept & failed).sum())
    lo, hi = wilson(k, failed.sum())
    rows.append(
        {
            "cause": "all fails: no kept rule fires",
            "kept_rules": "",
            "cause_fails": int(failed.sum()),
            "covered_by_own_kept_rules": k,
            "coverage": k / failed.sum() if failed.sum() else np.nan,
            "coverage_lo": float(lo),
            "coverage_hi": float(hi),
        }
    )
    return pd.DataFrame(rows)


def rule_to_dict(rule: R.Rule) -> dict:
    return {
        "id": rule.id,
        "cause": rule.cause,
        rule.mode: [{"col": c.col, "op": c.op, "value": c.value} for c in rule.clauses],
        "rationale": rule.rationale,
    }


def kept_path(cfg: Config) -> Path:
    return io.out_dir(cfg) / "rules_kept.json"


def load_kept(cfg: Config) -> tuple[list[R.Rule], dict]:
    """The kept rules with their resolved thresholds (what the engine uses)."""
    path = kept_path(cfg)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `stage2-rules` first (Phase 2)")
    rec = read_json(path)
    return [R.parse_rule(r, cfg) for r in rec["kept"]], rec


def run_validation(cfg: Config, prereg: dict) -> dict:
    """Phase 2: validate on train, report stability on val_tune, save the kept rules."""
    reasons = list(cfg["targets"]["reason_classes"])
    alpha = float(s2(cfg)["stats"]["alpha"])
    boot = {"B": int(s2(cfg)["stats"]["bootstrap_B"]), "seed": cfg.seed}
    raw = R.load_rules_file(cfg)
    rules = R.evidence_rules(cfg, raw)
    keep = R.keep_criteria(cfg, raw)

    train = io.load_period(cfg, "train")
    resolved, thresholds = R.resolve(rules, train)
    fires_tr = R.fire_matrix(train, resolved)
    lab_tr = io.load_labels(cfg, "train", train["trade_id"].to_numpy())
    table_tr = apply_keep(rule_metrics(fires_tr, lab_tr, resolved, reasons, alpha, **boot), keep)
    kept = [r for r, k in zip(resolved, table_tr["kept"], strict=True) if k]
    cof = cofire_matrix(fires_tr[[r.id for r in resolved]])
    cause_cof = cofire_matrix(cause_fires(fires_tr, kept, reasons))
    cov_tr = coverage_table(fires_tr, lab_tr, kept, reasons)
    n_train, fails_train = len(train), int(lab_tr["failed"].sum())
    del train, lab_tr

    vt = io.load_period(cfg, "val_tune")
    fires_vt = R.fire_matrix(vt, resolved)  # the train thresholds, unchanged
    lab_vt = io.load_labels(cfg, "val_tune", vt["trade_id"].to_numpy())
    table_vt = rule_metrics(fires_vt, lab_vt, resolved, reasons, alpha, **boot)
    table_vt["kept_on_train"] = table_tr["kept"].to_numpy()
    cov_vt = coverage_table(fires_vt, lab_vt, kept, reasons)

    record = {
        "mode": cfg.mode,
        "prereg_tag": "stage2-prereg",
        "prereg_commit": prereg.get("tag"),
        "deviation": prereg.get("deviation"),
        "keep_criteria": keep,
        "thresholds": thresholds,
        "train": {"rows": n_train, "fails": fails_train},
        "val_tune": {"rows": len(vt), "fails": int(lab_vt["failed"].sum())},
        "kept": [rule_to_dict(r) for r in kept],
        "dropped": [r.id for r, k in zip(resolved, table_tr["kept"], strict=True) if not k],
    }
    write_json(record, kept_path(cfg))
    log.info("Rules kept: %s; dropped: %s", [r.id for r in kept], record["dropped"])
    return {
        "record": record,
        "train": table_tr,
        "val_tune": table_vt,
        "cofire": cof,
        "cause_cofire": cause_cof,
        "coverage_train": cov_tr,
        "coverage_val_tune": cov_vt,
    }
