"""Component 1: the evidence-rule language and rule evaluation (label-free).

A rule is a list of clauses joined by ``all`` (and) or ``any`` (or)::

    {id: SSI_STATUS, cause: ssi_problem,
     all: [{col: ssi_match_status, op: in, value: [mismatch, missing]}]}

- Operators: ``==``, ``!=``, ``<``, ``<=``, ``>``, ``>=``, ``in``, ``not_in``, ``isnull``,
  ``notnull``. There is no ``eval``: each operator maps to one vectorised comparison.
- Every column must be one of the 20 model features; every category value must be a known level
  of that feature; binary features take 0 or 1; numeric comparisons take a number or
  ``{quantile: q}``, which ``resolve`` replaces by the q-quantile of the train feature
  distribution (train rows only).
- A comparison with a null value is false, so a rule never fires on a null by accident; use
  ``isnull`` to test for nulls explicitly.

The same language describes the static-rules baseline (``priority`` and ``action`` instead of
``cause``).
"""

from __future__ import annotations

import operator
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from settlefail.config import Config

OPS = ("==", "!=", "<", "<=", ">", ">=", "in", "not_in", "isnull", "notnull")
_CMP = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


class RuleError(ValueError):
    """An invalid rule or clause."""


@dataclass(frozen=True)
class Clause:
    col: str
    op: str
    value: object = None

    def text(self) -> str:
        if self.op in ("isnull", "notnull"):
            return f"{self.col} {self.op}"
        v = self.value
        if isinstance(v, (list, tuple)):
            v = "[" + ", ".join(str(x) for x in v) + "]"
        elif isinstance(v, dict):
            v = f"q{float(v['quantile']):g} of train"
        elif isinstance(v, float):
            v = f"{v:g}"
        return f"{self.col} {self.op} {v}"


@dataclass(frozen=True)
class Rule:
    """An evidence rule (``cause``) or a static baseline rule (``action``, ``priority``)."""

    id: str
    mode: str  # all | any
    clauses: tuple[Clause, ...]
    cause: str | None = None
    action: str | None = None
    priority: int | None = None
    rationale: str = ""

    def text(self) -> str:
        joiner = " AND " if self.mode == "all" else " OR "
        return joiner.join(c.text() for c in self.clauses)


def _feature_kinds(cfg: Config | dict) -> dict[str, str]:
    f = cfg["features"]
    kinds = {c: "categorical" for c in f["categorical"]}
    kinds.update({c: "binary" for c in f["binary"]})
    kinds.update({c: "numeric" for c in f["numeric"]})
    return kinds


def _is_number(v) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)


def validate_clause(clause: Clause, cfg: Config | dict, where: str = "") -> None:
    kinds = _feature_kinds(cfg)
    at = f"{where}: " if where else ""
    if clause.col not in kinds:
        raise RuleError(f"{at}{clause.col!r} is not one of the 20 model features")
    if clause.op not in OPS:
        raise RuleError(f"{at}operator {clause.op!r} not allowed (allowed: {', '.join(OPS)})")
    kind, v = kinds[clause.col], clause.value
    if clause.op in ("isnull", "notnull"):
        if v is not None:
            raise RuleError(f"{at}{clause.op} takes no value")
        return
    if kind == "categorical":
        levels = set(cfg["data"]["categories"][clause.col])
        values = v if clause.op in ("in", "not_in") else [v]
        if clause.op not in ("==", "!=", "in", "not_in"):
            raise RuleError(f"{at}{clause.col} is categorical: use ==, !=, in or not_in")
        if not isinstance(values, (list, tuple)) or not values:
            raise RuleError(f"{at}{clause.op} needs a non-empty list")
        unknown = [x for x in values if x not in levels]
        if unknown:
            raise RuleError(
                f"{at}unknown levels {unknown} of {clause.col} (levels {sorted(levels)})"
            )
        return
    if clause.op in ("in", "not_in"):
        if not isinstance(v, (list, tuple)) or not v or not all(_is_number(x) for x in v):
            raise RuleError(f"{at}{clause.op} on {clause.col} needs a list of numbers")
        if kind == "binary" and not set(v) <= {0, 1}:
            raise RuleError(f"{at}{clause.col} is binary: values must be 0 or 1")
        return
    if isinstance(v, dict):
        if kind != "numeric" or set(v) != {"quantile"} or not 0 < float(v["quantile"]) < 1:
            raise RuleError(f"{at}{{quantile: q}} needs a numeric feature and 0 < q < 1")
        return
    if not _is_number(v):
        raise RuleError(f"{at}{clause.col} {clause.op} needs a number, got {v!r}")
    if kind == "binary" and v not in (0, 1):
        raise RuleError(f"{at}{clause.col} is binary: value must be 0 or 1")


def _clauses(raw: list[dict]) -> tuple[Clause, ...]:
    out = []
    for c in raw:
        extra = set(c) - {"col", "op", "value"}
        if extra:
            raise RuleError(f"unknown clause keys {sorted(extra)}")
        out.append(Clause(str(c["col"]), str(c["op"]), c.get("value")))
    return tuple(out)


def parse_rule(raw: dict, cfg: Config | dict, kind: str = "evidence") -> Rule:
    """One rule from its YAML form; ``kind`` is ``evidence`` (needs ``id`` and ``cause``) or
    ``static`` (needs ``priority`` and ``action``)."""
    modes = [m for m in ("all", "any") if m in raw]
    if len(modes) != 1:
        raise RuleError(f"rule {raw.get('id', raw)} needs exactly one of all / any")
    mode = modes[0]
    clauses = _clauses(raw[mode])
    if not clauses:
        raise RuleError(f"rule {raw.get('id')} has no clauses")
    if kind == "evidence":
        rid, cause = str(raw["id"]), str(raw["cause"])
        if cause not in cfg["targets"]["reason_classes"]:
            raise RuleError(f"rule {rid}: unknown cause {cause!r}")
        rule = Rule(rid, mode, clauses, cause=cause, rationale=str(raw.get("rationale", "")))
    else:
        rid = f"STATIC_{int(raw['priority'])}"
        rule = Rule(rid, mode, clauses, action=str(raw["action"]), priority=int(raw["priority"]))
        if rule.action not in cfg["stage2"]["actions"][:4]:
            raise RuleError(f"{rid}: unknown acting action {rule.action!r}")
    for i, c in enumerate(clauses):
        validate_clause(c, cfg, f"{rid} clause {i + 1}")
    return rule


def load_rules_file(cfg: Config) -> dict:
    path = Path(cfg.root) / cfg["stage2"]["rules_file"]
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def evidence_rules(cfg: Config, raw: dict | None = None) -> list[Rule]:
    raw = raw or load_rules_file(cfg)
    rules = [parse_rule(r, cfg, "evidence") for r in raw["rules"]]
    ids = [r.id for r in rules]
    if len(ids) != len(set(ids)):
        raise RuleError("duplicate rule ids")
    return rules


def static_rules(cfg: Config) -> list[Rule]:
    rules = [parse_rule(r, cfg, "static") for r in cfg["stage2"]["static_rules"]["rules"]]
    prios = [r.priority for r in rules]
    if len(prios) != len(set(prios)):
        raise RuleError("static rules need distinct priorities")
    return sorted(rules, key=lambda r: r.priority)


def keep_criteria(cfg: Config, raw: dict | None = None) -> dict:
    raw = raw or load_rules_file(cfg)
    k = raw["keep_criteria"]
    return {
        "min_fired_fails": int(k["min_fired_fails"]),
        "min_precision_lower": float(k["min_precision_lower"]),
        "min_lift_lower": float(k["min_lift_lower"]),
    }


# --------------------------------------------------------------------------------------
# resolution and evaluation
# --------------------------------------------------------------------------------------
def quantile_columns(rules: list[Rule]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for r in rules:
        for c in r.clauses:
            if isinstance(c.value, dict):
                out.setdefault(c.col, []).append(float(c.value["quantile"]))
    return out


def resolve(rules: list[Rule], train: pd.DataFrame) -> tuple[list[Rule], dict[str, float]]:
    """Replace every ``{quantile: q}`` by the q-quantile of the train rows' feature values
    (nulls ignored). Returns the resolved rules and ``{"col@q": threshold}``."""
    thresholds: dict[str, float] = {}
    out = []
    for r in rules:
        new = []
        for c in r.clauses:
            if isinstance(c.value, dict):
                q = float(c.value["quantile"])
                key = f"{c.col}@{q:g}"
                if key not in thresholds:
                    vals = pd.to_numeric(train[c.col], errors="coerce").to_numpy(dtype=float)
                    thresholds[key] = float(np.nanquantile(vals, q))
                c = replace(c, value=thresholds[key])
            new.append(c)
        out.append(replace(r, clauses=tuple(new)))
    return out, thresholds


def clause_mask(df: pd.DataFrame, c: Clause) -> np.ndarray:
    """Vectorised clause; a null never satisfies a comparison."""
    s = df[c.col]
    present = s.notna().to_numpy()
    if c.op == "isnull":
        return ~present
    if c.op == "notnull":
        return present
    if isinstance(c.value, dict):
        raise RuleError(f"{c.text()}: resolve the quantile on train first")
    if c.op in ("in", "not_in"):
        hit = s.isin(list(c.value)).to_numpy()
        return (hit if c.op == "in" else ~hit) & present
    if isinstance(s.dtype, pd.CategoricalDtype):
        s = s.astype(object)
    res = _CMP[c.op](s, c.value)
    return np.asarray(res, dtype=bool) & present


def rule_mask(df: pd.DataFrame, rule: Rule) -> np.ndarray:
    masks = [clause_mask(df, c) for c in rule.clauses]
    return np.logical_and.reduce(masks) if rule.mode == "all" else np.logical_or.reduce(masks)


def fire_matrix(df: pd.DataFrame, rules: list[Rule]) -> pd.DataFrame:
    """One boolean column per rule (same row order as ``df``)."""
    return pd.DataFrame({r.id: rule_mask(df, r) for r in rules}, index=df.index)


def rules_table(rules: list[Rule]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"id": r.id, "cause": r.cause, "condition": r.text(), "rationale": r.rationale}
         for r in rules]
    )  # fmt: skip


def data_check(rules: list[Rule], train: pd.DataFrame, cfg: Config | dict) -> pd.DataFrame:
    """Label-free check before the pre-registration: every category value used by a rule is
    present in the train data, and the share of train trades on which each rule fires."""
    resolved, thresholds = resolve(rules, train)
    rows = []
    fires = fire_matrix(train, resolved)
    for r, rr in zip(rules, resolved, strict=True):
        missing = []
        for c in r.clauses:
            if c.op in ("==", "!=", "in", "not_in") and _feature_kinds(cfg)[c.col] != "numeric":
                values = c.value if isinstance(c.value, (list, tuple)) else [c.value]
                seen = set(train[c.col].dropna().astype(object).unique())
                missing += [f"{c.col}={v}" for v in values if v not in seen]
        rows.append(
            {
                "id": r.id,
                "cause": r.cause,
                "condition": rr.text(),
                "values_missing_in_train": ", ".join(missing),
                "train_trades_fired": int(fires[r.id].sum()),
                "train_share_fired": float(fires[r.id].mean()),
            }
        )
    out = pd.DataFrame(rows)
    out.attrs["thresholds"] = thresholds
    return out


# --------------------------------------------------------------------------------------
# the kept rules (written by Phase 2's validation, read by the engine)
# --------------------------------------------------------------------------------------
def rule_to_dict(rule: Rule) -> dict:
    """The YAML/JSON form of an evidence rule (``parse_rule`` reads it back)."""
    return {
        "id": rule.id,
        "cause": rule.cause,
        rule.mode: [{"col": c.col, "op": c.op, "value": c.value} for c in rule.clauses],
        "rationale": rule.rationale,
    }


def kept_path(cfg: Config) -> Path:
    from settlefail.stage2.io import out_dir

    return out_dir(cfg) / "rules_kept.json"


def load_kept(cfg: Config) -> tuple[list[Rule], dict]:
    """The kept rules with their thresholds as resolved on train (what the engine uses)."""
    from settlefail.utils.io import read_json

    path = kept_path(cfg)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `stage2-rules` first (Phase 2)")
    rec = read_json(path)
    return [parse_rule(r, cfg) for r in rec["kept"]], rec
