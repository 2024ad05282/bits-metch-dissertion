"""Phase 1 validation checks and the column profile.

Checks fail loudly: the results are written to ``reports/tables/data_validation.csv`` first,
then any FAIL that is not listed in ``data.validation_exceptions`` (each one explained in
decisions.md) raises ``DataValidationError``.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from settlefail.config import Config
from settlefail.data.load import HELPER_COLUMNS, LABEL_COLUMNS, expected_columns

PASS, FAIL, WARN, INFO, EXPLAINED = "PASS", "FAIL", "WARN", "INFO", "EXPLAINED"


class DataValidationError(RuntimeError):
    """Raised when a validation check fails and is not explained in decisions.md."""


@dataclass
class Check:
    check: str
    status: str
    expected: str
    actual: str
    detail: str = ""


def _pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def run_checks(
    df: pd.DataFrame,
    cfg: Config,
    unexpected: dict[str, list[str]],
    n_business_days: int,
    off_calendar_settle: int,
) -> list[Check]:
    """All Phase 1 checks on the interim table (one row per check)."""
    feats = cfg["features"]
    exp = cfg["data"]["expected"]
    tol = float(exp["tolerance_pp"]) / 100
    classes = cfg["targets"]["reason_classes"]
    out: list[Check] = []

    def add(
        name: str, ok: bool, expected: str, actual: str, detail: str = "", soft: bool = False
    ) -> None:
        out.append(Check(name, PASS if ok else (WARN if soft else FAIL), expected, actual, detail))

    cols = expected_columns(cfg)
    missing = [c for c in cols if c not in df.columns]
    extra = [c for c in df.columns if c not in cols and c not in HELPER_COLUMNS]
    add(
        "columns_present",
        not missing and not extra,
        f"{len(cols)} published columns",
        f"{len(cols) - len(missing)} present",
        f"missing={missing}; extra={extra}",
    )

    bad = [
        c
        for c in [*feats["categorical"], "fail_reason"]
        if not isinstance(df[c].dtype, pd.CategoricalDtype)
    ]
    bad += [c for c in feats["numeric"] if not pd.api.types.is_numeric_dtype(df[c])]
    bad += [
        c
        for c in [*feats["binary"], "failed", "scenario_mask"]
        if not pd.api.types.is_integer_dtype(df[c])
    ]
    bad += [
        c for c in ["trade_date", "settle_date"] if not pd.api.types.is_datetime64_any_dtype(df[c])
    ]
    add(
        "dtypes_sensible",
        not bad,
        "category / numeric / integer / datetime as documented",
        "all as expected" if not bad else f"{len(bad)} unexpected",
        f"bad={bad}",
    )

    add(
        "trade_id_unique",
        bool(df["trade_id"].is_unique),
        "unique",
        f"{df['trade_id'].nunique():,} unique of {len(df):,}",
    )

    n_before = int((df["settle_date"] < df["trade_date"]).sum())
    add(
        "settle_date_ge_trade_date",
        n_before == 0,
        "0 rows with settle_date < trade_date",
        f"{n_before:,} rows",
    )

    lag = df["settlement_lag_bd"].value_counts(normalize=True).sort_index()
    share_12 = float(lag.get(1, 0) + lag.get(2, 0))
    add(
        "settlement_lag_mostly_T1_T2",
        share_12 >= 0.9,
        ">= 90% settle T+1 or T+2",
        _pct(share_12),
        "; ".join(f"T+{int(k)}: {_pct(v)}" for k, v in lag.items()),
    )
    add(
        "settle_dates_on_business_days",
        off_calendar_settle / len(df) < 0.001,
        "< 0.1% of settle dates off the (extended) calendar",
        f"{off_calendar_settle:,} rows",
        "counted as the next business day (D-011)",
        soft=True,
    )

    for col, allowed in cfg["data"]["categories"].items():
        found = unexpected.get(col, [])
        present = [str(v) for v in df[col].dropna().unique()]
        absent = [a for a in allowed if a not in present]
        add(
            f"category_values_{col}",
            not found,
            f"only {allowed}",
            "no unexpected values" if not found else f"unexpected {found}",
            f"levels present={len(present)}; absent={absent}",
        )

    failed_vals = sorted(int(v) for v in df["failed"].dropna().unique())
    add("failed_is_binary", set(failed_vals) <= {0, 1}, "{0, 1}", str(failed_vals))

    reason_null = df["fail_reason"].isna()
    bad_iff = int(
        ((df["failed"] == 0) & ~reason_null).sum() + ((df["failed"] == 1) & reason_null).sum()
    )
    add(
        "fail_reason_null_iff_not_failed",
        bad_iff == 0,
        "fail_reason null exactly when failed = 0",
        f"{bad_iff:,} inconsistent rows",
    )

    reasons = df.loc[df["failed"] == 1, "fail_reason"].astype(object)
    bad_reason = sorted({str(r) for r in reasons.dropna().unique()} - set(classes))
    add(
        "fail_reason_classes",
        not bad_reason,
        f"one of {classes}",
        "all valid" if not bad_reason else f"unexpected {bad_reason}",
    )

    bin_bad = [c for c in feats["binary"] if not set(df[c].dropna().unique().tolist()) <= {0, 1}]
    add(
        "binary_features_are_0_1",
        not bin_bad,
        "values in {0, 1}",
        "ok" if not bin_bad else str(bin_bad),
    )

    rate = float(df["failed"].mean())
    add(
        "fail_rate",
        abs(rate - exp["fail_rate"]) <= tol,
        f"{_pct(exp['fail_rate'])} ± {exp['tolerance_pp']} pp (README)",
        _pct(rate),
    )

    shares = df.loc[df["failed"] == 1, "fail_reason"].value_counts(normalize=True)
    for r in classes:
        got = float(shares.get(r, 0.0))
        target = float(exp["reason_shares"][r])
        add(
            f"reason_share_{r}",
            abs(got - target) <= tol,
            f"{_pct(target)} ± {exp['tolerance_pp']} pp (README)",
            _pct(got),
        )

    add(
        "row_count",
        len(df) == int(exp["rows"]),
        f"{int(exp['rows']):,} (README)",
        f"{len(df):,}",
        soft=abs(len(df) - int(exp["rows"])) / int(exp["rows"]) < 0.01,
    )
    n_days = int(df["trade_date"].nunique())
    add(
        "distinct_business_days",
        n_days == int(exp["business_days"]) == n_business_days,
        f"{exp['business_days']} (README)",
        f"{n_days} trade dates; calendar has {n_business_days}",
    )
    n_months = int(df["month_idx"].nunique())
    add("months", n_months == int(exp["months"]), str(exp["months"]), str(n_months))

    must_be_complete = [
        c
        for c in df.columns
        if c not in ("fail_reason", *feats["numeric"], *feats["categorical"], *feats["binary"])
    ]
    nulls = {c: int(df[c].isna().sum()) for c in must_be_complete if df[c].isna().any()}
    add("no_nulls_in_ids_dates_labels", not nulls, "no nulls", "none" if not nulls else str(nulls))

    feat_nulls = {
        c: float(df[c].isna().mean())
        for c in [*feats["categorical"], *feats["binary"], *feats["numeric"]]
        if df[c].isna().any()
    }
    out.append(
        Check(
            "feature_null_rates",
            INFO,
            "reported (decided in Phase 2)",
            f"{len(feat_nulls)} features with nulls",
            "; ".join(f"{k}: {_pct(v)}" for k, v in feat_nulls.items()),
        )
    )
    return out


def split_checks(summary: pd.DataFrame, cfg: Config, problems: list[str]) -> list[Check]:
    """Checks on the processed split: integrity and the published split sizes."""
    pub = cfg["data"]["expected"]["published_split_rows"]
    rows = dict(zip(summary["split"], summary["rows"], strict=True))
    ours = {
        "train": rows.get("train", 0),
        "val": rows.get("val_tune", 0) + rows.get("val_cal", 0),
        "test": rows.get("test", 0),
    }
    same = all(int(ours[k]) == int(pub[k]) for k in pub)
    return [
        Check(
            "split_integrity",
            PASS if not problems else FAIL,
            "no overlap, months respected, gap dropped, labels known before the next period",
            "ok" if not problems else f"{len(problems)} problems",
            "; ".join(problems),
        ),
        Check(
            "published_split_sizes",
            PASS if same else WARN,
            f"train {pub['train']:,} / val {pub['val']:,} / test {pub['test']:,} (coverage report)",
            f"train {ours['train']:,} / val {ours['val']:,} / test {ours['test']:,}",
        ),
    ]


def checks_frame(checks: list[Check], exceptions: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame([asdict(c) for c in checks])
    explained = frame["check"].isin(exceptions) & (frame["status"] == FAIL)
    frame.loc[explained, "status"] = EXPLAINED
    return frame


def enforce(frame: pd.DataFrame) -> None:
    failed = frame.loc[frame["status"] == FAIL, "check"].tolist()
    if failed:
        raise DataValidationError(
            f"Data validation failed: {failed}. See data_validation.csv; "
            "fix the data or explain each one in decisions.md and list it "
            "in data.validation_exceptions."
        )


def column_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Null rate per column and value ranges (min, max, quantiles) or top levels."""
    rows = []
    for col in df.columns:
        s = df[col]
        row: dict[str, object] = {
            "column": col,
            "dtype": str(s.dtype),
            "null_rate": float(s.isna().mean()),
            "n_unique": int(s.nunique(dropna=True)),
        }
        if pd.api.types.is_datetime64_any_dtype(s):
            row.update({"min": s.min().strftime("%Y-%m-%d"), "max": s.max().strftime("%Y-%m-%d")})
        elif pd.api.types.is_numeric_dtype(s):
            q = s.astype("float64").quantile([0.01, 0.25, 0.5, 0.75, 0.99])
            row.update(
                {
                    "min": float(s.min()),
                    "p01": q[0.01],
                    "p25": q[0.25],
                    "median": q[0.5],
                    "p75": q[0.75],
                    "p99": q[0.99],
                    "max": float(s.max()),
                }
            )
        else:
            top = s.value_counts(normalize=True).head(6)
            row["levels"] = "; ".join(f"{k}: {v:.3f}" for k, v in top.items())
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Data dictionary
# --------------------------------------------------------------------------------------
_ID_DOCS = {
    "trade_id": "Unique trade identifier.",
    "trade_date": "Execution (trade) date.",
    "settle_date": "Contractual settlement date.",
    "desk_id": "Trading desk identifier.",
    "cpty_id": "Counterparty identifier (`data/reference/counterparties.parquet`).",
    "sec_id": "Security identifier (`data/reference/securities.parquet`).",
    "notional": "Trade size (notional amount).",
    "failed": "Label: 1 if the trade failed to settle, else 0.",
    "fail_reason": "Fail cause: ssi_problem, shortfall, unmatched or other; null when failed = 0.",
    "scenario_mask": "Bitmask of generator scenarios; used only for evaluation breakdowns.",
    "month_idx": "Helper added in the interim layer: month number 1-24 from trade_date.",
    "settlement_lag_bd": "Helper added in the interim layer: business days from trade_date to "
    "settle_date on the reference calendar (D-011).",
}


def parse_readme_features(readme: str) -> dict[str, tuple[str, str]]:
    """Feature name -> (type, description) from the README's feature table."""
    out = {}
    for line in readme.splitlines():
        m = re.match(r"^\|\s*\d+\s*\|\s*`([^`]+)`\s*\|\s*([^|]+?)\s*\|\s*(.+?)\s*\|\s*$", line)
        if m:
            out[m.group(1)] = (m.group(2), m.group(3))
    return out


def data_dictionary_md(cfg: Config, profile: pd.DataFrame, readme_path: Path) -> str:
    feats = cfg["features"]
    docs = parse_readme_features(readme_path.read_text(encoding="utf-8"))
    role = {c: "id / date / size (never an input)" for c in feats["forbidden"]}
    role.update({c: "target (never an input)" for c in LABEL_COLUMNS})
    role.update(
        {
            c: f"feature ({kind})"
            for kind in ("categorical", "binary", "numeric")
            for c in feats[kind]
        }
    )
    role.update({c: "helper (never an input)" for c in HELPER_COLUMNS})
    lines = [
        "# Data dictionary",
        "",
        "Generated by `build-data` from the dataset README (descriptions) and the full interim "
        f"table (dtypes, null rates, ranges). Dataset revision `{cfg['data']['hf_revision']}`.",
        "",
        "Model inputs are exactly the 20 features, returned by "
        "`settlefail.features.preprocess.get_model_inputs()`.",
        "",
        "| Column | Role | dtype | Null rate | Range or levels | Description |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in profile.iterrows():
        col = r["column"]
        if "levels" in r and isinstance(r.get("levels"), str):
            rng = r["levels"]
        elif pd.notna(r.get("min")) and pd.notna(r.get("max")):
            rng = (
                f"{r['min']} to {r['max']}"
                if isinstance(r["min"], str)
                else f"{r['min']:.4g} to {r['max']:.4g} (median {r['median']:.4g})"
            )
        else:
            rng = ""
        desc = docs.get(col, ("", _ID_DOCS.get(col, "")))[1]
        lines.append(
            f"| `{col}` | {role.get(col, '')} | {r['dtype']} | {100 * r['null_rate']:.2f}% | "
            f"{rng} | {desc} |"
        )
    lines += [
        "",
        "Category levels (README): "
        + "; ".join(f"`{k}`: {', '.join(v)}" for k, v in cfg["data"]["categories"].items()),
        "",
    ]
    return "\n".join(lines)


def off_calendar_count(settle_days: np.ndarray, bdays: np.ndarray) -> int:
    return int((~np.isin(settle_days, bdays)).sum())
