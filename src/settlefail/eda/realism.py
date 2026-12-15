"""Realism-check template (Phase 3).

Synthetic-side numbers (train + validation) sit next to two empty columns, "public statistic"
and "source", which the student fills in from published sources (for example ESMA, ECB, DTCC,
SEC or NY Fed material). The pipeline never enters an external number itself (rule 6).
"""

from __future__ import annotations

import pandas as pd

from settlefail.audit.stats_tests import proportion_diff_ci

PUBLIC_COLUMNS = ("public statistic", "source")


def pct(p: float, lo: float | None = None, hi: float | None = None) -> str:
    """A rate as a percentage, optionally with its CI: ``2.66% [2.64%, 2.68%]``."""
    text = f"{100 * p:.2f}%"
    return text if lo is None or hi is None else f"{text} [{100 * lo:.2f}%, {100 * hi:.2f}%]"


def _contrast(p1: float, p0: float, rr: float, lo: float, hi: float) -> str:
    return f"{pct(p1)} vs {pct(p0)}; risk ratio {rr:.2f} [{lo:.2f}, {hi:.2f}]"


def realism_template(
    overall: dict,
    by_asset: pd.DataFrame,
    flags: pd.DataFrame,
    volatility: pd.DataFrame,
    reason_mix: dict[str, float],
) -> pd.DataFrame:
    """Rows required by the spec: overall fail rate, fail rate by asset class, period-end vs not,
    volatility effect, cross-border effect and reason mix.

    ``by_asset``: rows of the category table for asset_class (level, fail_rate, CI);
    ``flags``: the flag table (one row per binary feature); ``volatility``: the bucket table
    ordered from the lowest to the highest bucket, with rows and fails.
    """
    rows: list[tuple[str, str, str]] = [
        (
            "Overall",
            "Fail rate (share of trades that failed)",
            pct(overall["fail_rate"], overall["lo"], overall["hi"]),
        ),
    ]
    for r in by_asset.itertuples(index=False):
        rows.append(
            (
                "Asset class",
                f"Fail rate: {r.level}",
                pct(r.fail_rate, r.fail_rate_lo, r.fail_rate_hi),
            )
        )
    f = flags.set_index("feature")
    for feat, area, metric in (
        ("is_period_end", "Period end", "Fail rate at period end vs other days"),
        ("is_cross_border", "Cross-border", "Fail rate of cross-border vs domestic trades"),
    ):
        if feat in f.index:
            r = f.loc[feat]
            rows.append(
                (
                    area,
                    metric,
                    _contrast(
                        r["fail_rate_with"],
                        r["fail_rate_without"],
                        r["risk_ratio"],
                        r["rr_lo"],
                        r["rr_hi"],
                    ),
                )
            )
    if len(volatility) >= 2:
        top, bottom = volatility.iloc[-1], volatility.iloc[0]
        c = proportion_diff_ci(
            int(top["fails"]), int(top["rows"]), int(bottom["fails"]), int(bottom["rows"])
        )
        rows.append(
            (
                "Volatility",
                f"Fail rate on the most vs least volatile days ({top['bucket']} vs "
                f"{bottom['bucket']} of train days by market_volatility_level)",
                _contrast(c["p1"], c["p0"], c["risk_ratio"], c["rr_lo"], c["rr_hi"]),
            )
        )
    for reason, share in reason_mix.items():
        rows.append(("Reason mix", f"Share of fails: {reason}", pct(share)))
    out = pd.DataFrame(rows, columns=["area", "metric", "synthetic value (train + validation)"])
    for col in PUBLIC_COLUMNS:
        out[col] = ""
    return out
