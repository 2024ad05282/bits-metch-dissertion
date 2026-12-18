"""Stage 2 configuration: ``configs/stage2.yaml`` merged under the mode config.

``load_stage2_config("configs/dev.yaml")`` loads the Stage 1 config as usual, then merges
``configs/stage2.yaml`` *under* it, so the ``stage2:`` block of ``configs/dev.yaml`` (the dev
overrides) wins. Stage 1 commands never see ``configs/stage2.yaml``: their resolved configs and
code paths are unchanged.

The checks in ``validate_stage2`` fail early on a config that would break a Stage 2 rule
(spec section 1): every money, effectiveness, time and limit value needs a source (rule 7), the
scope must be known (rule 4), and the probabilities must be probabilities.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import yaml

from settlefail.config import Config, deep_merge, load_config

SCOPES = ("midterm", "final")
STAGE2_FILE = "configs/stage2.yaml"
ACTING = ("fix_ssi", "arrange_borrow", "chase_confirmation", "escalate")
NO_ACTION = "no_action"


def _read_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_stage2_config(path: str | Path | None = None) -> Config:
    """The mode config (dev or full) with ``configs/stage2.yaml`` merged under it."""
    cfg = load_config(path)
    base = _read_yaml(cfg.root / STAGE2_FILE)
    data = deep_merge(base, cfg.to_dict())
    validate_stage2(data)
    return Config(data, source=cfg.source, root=cfg.root)


def s2(cfg: Config | dict) -> dict:
    """The ``stage2`` block of a resolved config."""
    if "stage2" not in cfg:
        raise KeyError("No stage2 block: load the config with load_stage2_config()")
    return cfg["stage2"]


def value(entry: Any) -> Any:
    """``{value: x, source: ...}`` -> x; plain values pass through."""
    return entry["value"] if isinstance(entry, dict) and "value" in entry else entry


def _need(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(f"configs/stage2.yaml: {msg}")


def validate_stage2(data: dict) -> None:
    """Raise ``ValueError`` on a Stage 2 config that breaks a rule of the spec."""
    s = data.get("stage2")
    _need(isinstance(s, dict), "missing the stage2 block")
    _need(s.get("scope") in SCOPES, f"stage2.scope must be one of {SCOPES}")
    reasons = list(data["targets"]["reason_classes"])
    _need(list(s["actions"]) == [*ACTING, NO_ACTION], f"actions must be {[*ACTING, NO_ACTION]}")
    _need(set(s["reason_to_action"]) == set(reasons), "reason_to_action must map every reason")
    _need(set(s["reason_to_action"].values()) <= set(ACTING), "reason_to_action: unknown action")
    for group in ("money", "penalty_rate_bp_per_day", "days_late_by_reason"):
        for key, entry in s[group].items():
            _need(
                isinstance(entry, dict) and "value" in entry and entry.get("source"),
                f"{group}.{key} needs a value and a source (rule 7)",
            )
    asset_classes = set(data["data"]["categories"]["asset_class"])
    _need(set(s["penalty_rate_bp_per_day"]) == asset_classes, "a penalty rate per asset class")
    _need(set(s["days_late_by_reason"]) == set(reasons), "days_late_by_reason per reason")
    for a in s["actions"]:
        p = s["action_params"].get(a)
        _need(isinstance(p, dict) and p.get("source"), f"action_params.{a} needs a source")
        for k in ("hours", "cost_eur", "cost_bp_notional"):
            _need(float(p[k]) >= 0, f"action_params.{a}.{k} must be >= 0")
        _need((float(p["hours"]) > 0) == (a != NO_ACTION), f"action_params.{a}.hours")
    for a in ACTING:
        row = s["effectiveness"].get(a)
        _need(isinstance(row, dict) and set(row) == set(reasons), f"effectiveness.{a}")
        _need(all(0.0 <= float(v) <= 1.0 for v in row.values()), f"effectiveness.{a} in [0, 1]")
    for group in ("effectiveness", "capacity", "escalation", "confidence"):
        _need(bool(s.get("sources", {}).get(group)), f"sources.{group} is missing (rule 7)")
    cap = s["capacity"]
    _need(all(0 < float(b) <= 1 for b in cap["budgets"]), "capacity.budgets in (0, 1]")
    _need(cap["primary_budget"] in cap["budgets"], "capacity.primary_budget not in budgets")
    feats = {*data["features"]["categorical"], *data["features"]["binary"]}
    feats |= set(data["features"]["numeric"])
    fmap = s["confidence"]["feature_cause_map"]
    _need(set(fmap) <= set(reasons), "confidence.feature_cause_map: unknown cause")
    mapped = [f for fs in fmap.values() for f in fs]
    _need(set(mapped) <= feats, "confidence.feature_cause_map: unknown feature")
    _need(len(mapped) == len(set(mapped)), "confidence.feature_cause_map: a feature maps twice")
    esc = s["escalation"]
    _need(0 < float(esc["high_value_notional_quantile"]) < 1, "high_value_notional_quantile")


def file_hash(cfg: Config, *paths: str) -> str:
    """SHA-256 over the given config files (the pre-registration hash). Line endings are
    normalised to LF first, so a Windows checkout (CRLF) and a Unix one give the same hash."""
    h = hashlib.sha256()
    for p in paths:
        h.update(p.encode("utf-8"))
        h.update((cfg.root / p).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def prereg_files(cfg: Config) -> list[str]:
    return [STAGE2_FILE, str(s2(cfg)["rules_file"])]
