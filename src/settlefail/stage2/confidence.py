"""Component 2: the confidence scorer (label-free).

Let r1 be the most likely reason and m = q(r1) − q(r2) its margin over the second one.

- **Rule support:** ``agree`` if a kept rule for r1 fires; ``conflict`` if kept rules fire only
  for other causes; ``none`` otherwise.
- **SHAP support:** each top-3 SHAP feature with a positive contribution is mapped to a cause
  with ``feature_cause_map``: ``agree`` if any maps to r1; ``conflict`` if they map only to other
  causes; ``none`` if none maps to a cause (general-risk features).
- **Score:** points(rule support) + points(SHAP support) + 1 if m ≥ ``margin_high``, − 1 if
  m < ``margin_low``.
- **Level:** ``high`` if score ≥ ``high_min_score``, ``medium`` if score ≥ ``medium_min_score``,
  otherwise ``low``.

The SHAP values come from Stage 1's XGBoost, even on trades where ``model_used`` is TabPFN.
Ties in the reason probabilities go to the first reason in the config order (deterministic).
Ablations: A1 sets rule support to ``none`` everywhere; A2 sets every level to ``medium``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from settlefail.stage2.config import s2
from settlefail.stage2.rules import Rule

SUPPORT = ("agree", "conflict", "none")
LEVELS = ("low", "medium", "high")
SHAP_RANKS = (1, 2, 3)


@dataclass(frozen=True)
class ConfidenceParams:
    reasons: tuple[str, ...]
    points: dict[str, float]
    margin_high: float
    margin_low: float
    high_min_score: float
    medium_min_score: float
    feature_cause: dict[str, str]  # feature -> cause; unlisted features are general risk

    @classmethod
    def from_config(cls, cfg) -> ConfidenceParams:
        c = s2(cfg)["confidence"]
        reasons = tuple(cfg["targets"]["reason_classes"])
        fmap: dict[str, str] = {}
        for cause, feats in c["feature_cause_map"].items():
            if cause not in reasons:
                raise ValueError(f"feature_cause_map: unknown cause {cause!r}")
            for f in feats:
                if f in fmap:
                    raise ValueError(f"feature_cause_map: {f} is mapped to two causes")
                fmap[f] = cause
        return cls(
            reasons=reasons,
            points={k: float(v) for k, v in c["points"].items()},
            margin_high=float(c["margin_high"]),
            margin_low=float(c["margin_low"]),
            high_min_score=float(c["high_min_score"]),
            medium_min_score=float(c["medium_min_score"]),
            feature_cause=fmap,
        )


def top_two(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Index of the most likely reason and the margin q(r1) − q(r2) per row."""
    order = np.argsort(-q, axis=1, kind="stable")
    rows = np.arange(len(q))
    r1 = order[:, 0]
    margin = q[rows, r1] - q[rows, order[:, 1]]
    return r1, margin


def cause_flags(fires: pd.DataFrame, rules: list[Rule], reasons) -> np.ndarray:
    """(n, R) boolean: whether a kept rule for each cause fires."""
    out = np.zeros((len(fires), len(reasons)), dtype=bool)
    for j, c in enumerate(reasons):
        ids = [r.id for r in rules if r.cause == c]
        if ids:
            out[:, j] = fires[ids].to_numpy(dtype=bool).any(axis=1)
    return out


def support_from_flags(flags: np.ndarray, r1: np.ndarray) -> np.ndarray:
    """``agree`` / ``conflict`` / ``none`` from per-cause flags (n, R) and r1."""
    own = flags[np.arange(len(r1)), r1]
    other = flags.any(axis=1) & ~own
    return np.where(own, "agree", np.where(other, "conflict", "none")).astype(object)


def shap_flags(df: pd.DataFrame, params: ConfidenceParams) -> np.ndarray:
    """(n, R) boolean: whether a top-3 SHAP feature with a positive contribution maps to each
    cause."""
    out = np.zeros((len(df), len(params.reasons)), dtype=bool)
    idx = {c: j for j, c in enumerate(params.reasons)}
    for k in SHAP_RANKS:
        feat = df[f"shap_top{k}_feature"].astype(object).to_numpy()
        contrib = pd.to_numeric(df[f"shap_top{k}_contrib"], errors="coerce").to_numpy(float)
        cause = pd.Series(feat).map(params.feature_cause).to_numpy(dtype=object)
        ok = (contrib > 0) & pd.notna(cause)
        for c, j in idx.items():
            out[:, j] |= ok & (cause == c)
    return out


def score_confidence(
    q: np.ndarray,
    rule_flags: np.ndarray,
    shap_cause_flags: np.ndarray,
    params: ConfidenceParams,
    use_rules: bool = True,
    use_scorer: bool = True,
) -> pd.DataFrame:
    """Per trade: r1, margin, rule and SHAP support, score and level.

    ``use_rules=False`` is ablation A1 (rule support always ``none``); ``use_scorer=False`` is
    ablation A2 (every level ``medium``; the parts are still reported)."""
    r1, margin = top_two(q)
    rule = support_from_flags(rule_flags, r1)
    if not use_rules:
        rule = np.full(len(r1), "none", dtype=object)
    shap = support_from_flags(shap_cause_flags, r1)
    pts = params.points
    rule_pts = np.select(
        [rule == "agree", rule == "conflict"], [pts["rule_agree"], pts["rule_conflict"]], 0.0
    )
    shap_pts = np.select(
        [shap == "agree", shap == "conflict"], [pts["shap_agree"], pts["shap_conflict"]], 0.0
    )
    margin_pts = np.where(
        margin >= params.margin_high, 1.0, np.where(margin < params.margin_low, -1.0, 0.0)
    )
    score = rule_pts + shap_pts + margin_pts
    level = np.where(
        score >= params.high_min_score,
        "high",
        np.where(score >= params.medium_min_score, "medium", "low"),
    ).astype(object)
    if not use_scorer:
        level = np.full(len(r1), "medium", dtype=object)
    return pd.DataFrame(
        {
            "r1": np.asarray(params.reasons, dtype=object)[r1],
            "margin": margin,
            "rule_support": rule,
            "shap_support": shap,
            "rule_points": rule_pts,
            "shap_points": shap_pts,
            "margin_points": margin_pts,
            "conf_score": score,
            "confidence": level,
        }
    )
