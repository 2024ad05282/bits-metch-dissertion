"""Phase 1 orchestration: interim layer, validation, processed splits (full and dev)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from settlefail.config import Config
from settlefail.data.calendar import (
    business_day_lag,
    business_days_from_calendar,
    extend_business_days,
    month_index,
    to_days,
)
from settlefail.data.load import SPLITS, interim_path, load_raw_trades, load_reference
from settlefail.data.sample import dev_sample
from settlefail.data.split import GAP, assign_splits, check_split_integrity, gap_days, split_summary
from settlefail.data.validate import (
    checks_frame,
    column_profile,
    data_dictionary_md,
    enforce,
    off_calendar_count,
    run_checks,
    split_checks,
)
from settlefail.utils.io import ensure_dir, save_table, write_text

log = logging.getLogger(__name__)


def build_data(cfg: Config) -> dict[str, Any]:
    """Build the interim and processed layers. Returns metrics and the files written."""
    trades, unexpected = load_raw_trades(cfg)
    bdays = business_days_from_calendar(load_reference(cfg, "calendar"))
    first_month = pd.Period(pd.Timestamp(bdays.min()), freq="M")
    trade_days, settle_days = to_days(trades["trade_date"]), to_days(trades["settle_date"])
    bdays_ext = extend_business_days(bdays, settle_days)

    trades["month_idx"] = month_index(trade_days, first_month).astype(np.int8)
    trades["settlement_lag_bd"] = business_day_lag(trade_days, settle_days, bdays_ext).astype(
        np.int8
    )

    checks = run_checks(
        trades,
        cfg,
        unexpected,
        n_business_days=len(bdays),
        off_calendar_settle=off_calendar_count(settle_days, bdays_ext),
    )

    # processed layer (in memory first, so the split checks join the validation table)
    split = assign_splits(trades["month_idx"].to_numpy(), trade_days, cfg, bdays, first_month)
    gap = gap_days(cfg, bdays, first_month)
    full = {s: trades.loc[split == s].reset_index(drop=True) for s in SPLITS}
    kept = trades.loc[split != GAP]
    dev_all = dev_sample(kept, float(cfg["data"]["dev_sample_frac_per_month"]), cfg.seed)
    dev_split = split[dev_all.index.to_numpy()]
    dev = {s: dev_all.loc[dev_split == s].reset_index(drop=True) for s in SPLITS}

    classes = cfg["targets"]["reason_classes"]
    with_gap = trades.assign(split=split)
    summary_full = split_summary(with_gap, "split", classes)
    summary_dev = split_summary(dev_all.assign(split=dev_split), "split", classes)
    problems = check_split_integrity(full, cfg, gap) + [
        f"dev: {p}" for p in check_split_integrity(dev, cfg, gap)
    ]
    checks += split_checks(summary_full, cfg, problems)

    frame = checks_frame(checks, cfg["data"].get("validation_exceptions", []) or [])
    profile = column_profile(trades)
    tables = cfg.tables_dir
    written = [
        *save_table(frame, "data_validation", tables),
        *save_table(profile, "data_profile", tables),
        *save_table(summary_full, "split_summary", tables),
        *save_table(summary_dev, "split_summary_dev", tables),
    ]
    log.info("Validation: %s", frame["status"].value_counts().to_dict())
    enforce(frame)  # fails loudly before anything is written to the data layers

    ipath = interim_path(cfg)
    ensure_dir(ipath.parent)
    trades.to_parquet(ipath, index=False)
    written.append(ipath)
    for mode, parts, summary in (("full", full, summary_full), ("dev", dev, summary_dev)):
        out_dir = ensure_dir(cfg.path("processed") / mode)
        for s, part in parts.items():
            part.to_parquet(out_dir / f"{s}.parquet", index=False)
            written.append(out_dir / f"{s}.parquet")
        summary.to_csv(out_dir / "split_summary.csv", index=False)
        written.append(out_dir / "split_summary.csv")

    readme = cfg.raw_dir / "README.md"
    written.append(
        write_text(
            cfg.root / "docs" / "data_dictionary.md", data_dictionary_md(cfg, profile, readme)
        )
    )
    metrics = {
        "rows": len(trades),
        "fail_rate": float(trades["failed"].mean()),
        "rows_per_split_full": {s: len(p) for s, p in full.items()},
        "rows_per_split_dev": {s: len(p) for s, p in dev.items()},
        "gap_rows": int((split == GAP).sum()),
        "validation_status": frame["status"].value_counts().to_dict(),
    }
    return {"metrics": metrics, "written": [Path(p) for p in written]}
