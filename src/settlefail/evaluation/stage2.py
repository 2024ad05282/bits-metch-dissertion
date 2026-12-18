"""Stage 2 contract (``export-stage2``): the Stage 1 outputs that the Stage 2 action engine reads.

Written to ``outputs/stage1/``:

- ``scores_{split}.parquet`` (val_cal and test): one row per trade with identifiers and context
  columns, calibrated P(fail) per model, the routed P(fail) and the model used, P(reason | fail),
  the joint probabilities P(fail) x P(reason | fail) and the top-3 TreeSHAP explanation;
- ``labels_{split}.parquet``: the outcomes, for **evaluation only** (also marked in the parquet
  metadata);
- ``schema.json``: every column with its type, whether it may be null and what it means.

``docs/stage2_contract.md`` is generated from the same schema, and ``validate_contract`` checks
the files against it (used by the tests). val_cal scores are the out-of-fold calibrated ones
(honest for tuning Stage 2); test scores use the calibrators refitted on all of val_cal. The test
files are written only after the one-time test evaluation is complete, because the labels file
reads the test labels.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from settlefail.config import Config
from settlefail.data.load import load_split
from settlefail.evaluation import phase9
from settlefail.models import phase6, phase7, reason, routing
from settlefail.utils.io import ensure_dir, read_json, write_json, write_text
from settlefail.utils.system import git_info

log = logging.getLogger(__name__)

VERSION = "1.0"
SPLITS = ("val_cal", "test")
MODEL_USED = ("xgb", "tabpfn")
METADATA_KEY = b"settlefail"
TOL = 1e-6

# (name, kind, nullable, description); kinds: int, float, datetime, string, bool
ID_COLUMNS = [
    ("trade_id", "int", False, "Trade identifier; the join key to every other Stage 1 file and "
     "to the raw features in data/processed/full/*.parquet"),
    ("trade_date", "datetime", False, "Trade date"),
    ("settle_date", "datetime", False, "Intended settlement date; the daily grouping column of "
     "every daily top-k metric (evaluation.daily_group_col)"),
    ("desk_id", "int", False, "Desk identifier (never a model input)"),
    ("cpty_id", "int", False, "Counterparty identifier (never a model input)"),
    ("sec_id", "int", False, "Security identifier (never a model input)"),
    ("notional", "float", False, "Trade notional (never a model input; for Stage 2 cost "
     "weighting)"),
    ("asset_class", "string", False, "Asset class"),
    ("cpty_type", "string", False, "Counterparty type"),
    ("settlement_lag_bd", "int", False, "Business days from trade date to settlement date"),
    ("split", "string", False, "val_cal or test"),
    ("cold_start", "bool", False, "True when the counterparty does not appear in the train "
     "months (the routing segment cold_start)"),
]  # fmt: skip
SCORE_COLUMNS = [
    ("p_fail_lr", "float", False, "Logistic regression P(fail), calibrated"),
    ("p_fail_xgb", "float", False, "XGBoost P(fail), calibrated"),
    ("p_fail_tabpfn", "float", True, "TabPFN P(fail) with the full train set as context, "
     "calibrated; on test only for the rows TabPFN scored (the comparison sample and the "
     "segments routed to TabPFN), null elsewhere"),
    ("p_fail_final", "float", False, "The routed P(fail): p_fail_tabpfn where model_used is "
     "tabpfn, else p_fail_xgb. The probability Stage 2 should use"),
    ("model_used", "string", False, "The model behind p_fail_final: xgb or tabpfn (routing rule "
     "of models/routing.json, fitted on val_cal)"),
]  # fmt: skip
SHAP_RANKS = (1, 2, 3)


def reason_columns(cfg: Config) -> list[tuple[str, str, bool, str]]:
    classes = list(cfg["targets"]["reason_classes"])
    cols = [
        (f"p_reason_{c}", "float", False, f"P(fail_reason = {c} | fail); the four sum to 1")
        for c in classes
    ]
    cols += [
        (f"p_joint_{c}", "float", False, f"p_fail_final x p_reason_{c}: P(fail with reason {c})")
        for c in classes
    ]
    return cols


def shap_columns() -> list[tuple[str, str, bool, str]]:
    cols = []
    for r in SHAP_RANKS:
        cols += [
            (f"shap_top{r}_feature", "string", False, f"Feature with the {_rank(r)} largest "
             "absolute TreeSHAP contribution to the XGBoost score"),
            (f"shap_top{r}_value", "string", False, "That feature's value, as text "
             "('missing' when absent)"),
            (f"shap_top{r}_contrib", "float", False, "Its contribution in log-odds of the raw "
             "XGBoost margin (positive = raises the fail risk)"),
        ]  # fmt: skip
    return cols


def _rank(r: int) -> str:
    return {1: "1st", 2: "2nd", 3: "3rd"}[r]


LABEL_COLUMNS = [
    ("trade_id", "int", False, "Trade identifier"),
    ("failed", "int", False, "1 if the trade failed to settle on the intended date, else 0"),
    ("fail_reason", "string", True, "ssi_problem, shortfall, unmatched or other; null when "
     "failed = 0"),
    ("scenario_mask", "int", False, "Bit mask of the dataset's published scenario flags"),
]  # fmt: skip


def score_schema(cfg: Config) -> list[tuple[str, str, bool, str]]:
    return [*ID_COLUMNS, *SCORE_COLUMNS, *reason_columns(cfg), *shap_columns()]


def stage1_dir(cfg: Config) -> Path:
    return cfg.outputs_dir / "stage1"


def scores_path(cfg: Config, split: str) -> Path:
    return stage1_dir(cfg) / f"scores_{split}.parquet"


def labels_path(cfg: Config, split: str) -> Path:
    return stage1_dir(cfg) / f"labels_{split}.parquet"


def schema_path(cfg: Config) -> Path:
    return stage1_dir(cfg) / "schema.json"


def input_files(cfg: Config) -> list[Path]:
    """The files ``export`` reads (those that exist), for the run manifest."""
    from settlefail.data.load import split_path

    paths = [split_path(cfg, s) for s in SPLITS]
    paths += [phase6.calibrated_path(cfg), phase7.score_path(cfg, "val_cal")]
    paths += [routing.score_path(cfg), phase9.test_scores_path(cfg), phase9.lock_path(cfg)]
    for s in SPLITS:
        paths += [reason.score_path(cfg, s), phase6.shap_path(cfg, s)]
    return [p for p in paths if p.exists()]


def contract_doc_path(cfg: Config) -> Path:
    """docs/stage2_contract.md in full mode; next to the dev files in dev mode."""
    if cfg.mode == "full":
        return cfg.root / "docs" / "stage2_contract.md"
    return stage1_dir(cfg) / "stage2_contract.md"


# --------------------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------------------
def _aligned(df: pd.DataFrame, ids: np.ndarray, what: str) -> pd.DataFrame:
    if not np.array_equal(df["trade_id"].to_numpy(), ids):
        raise ValueError(f"{what} does not line up with the split: rerun the command behind it")
    return df.reset_index(drop=True)


def build_scores(cfg: Config, split: str) -> pd.DataFrame:
    """The scores table of one split, from the saved Phase 4-9 artifacts (no label is read)."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}")
    ids_cols = [c for c, *_ in ID_COLUMNS if c not in ("split", "cold_start")]
    base = load_split(cfg, split, columns=ids_cols, labels=False).reset_index(drop=True)
    ids = base["trade_id"].to_numpy()
    if split == "val_cal":
        cal = _aligned(pd.read_parquet(phase6.calibrated_path(cfg)), ids, "calibrated_val_cal")
        tab = _aligned(pd.read_parquet(phase7.score_path(cfg, "val_cal")), ids, "tabpfn_val_cal")
        rt = _aligned(pd.read_parquet(routing.score_path(cfg)), ids, "routed_val_cal")
        p = {
            "p_fail_lr": cal["p_fail_lr"],
            "p_fail_xgb": cal["p_fail_xgb"],
            "p_fail_tabpfn": tab["p_fail_tabpfn"],
            "p_fail_final": rt["p_fail_final"],
            "model_used": rt["model_used"],
            "cold_start": rt["cold_start"],
        }
    else:
        path = phase9.test_scores_path(cfg)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run `evaluate --final` first")
        ft = _aligned(pd.read_parquet(path), ids, "final_test")
        p = {
            k: ft[k]
            for k in (
                "p_fail_lr",
                "p_fail_xgb",
                "p_fail_tabpfn",
                "p_fail_final",
                "model_used",
                "cold_start",
            )
        }
    rs = _aligned(pd.read_parquet(reason.score_path(cfg, split)), ids, f"reason_{split}")
    sh = _aligned(pd.read_parquet(phase6.shap_path(cfg, split)), ids, f"shap_{split}")
    out = base.copy()
    for col in ("asset_class", "cpty_type"):
        out[col] = out[col].astype(str)
    out["split"] = split
    out["cold_start"] = p.pop("cold_start").to_numpy(dtype=bool)
    for k, v in p.items():
        out[k] = v.to_numpy(dtype=str) if k == "model_used" else v.to_numpy(dtype=np.float64)
    classes = list(cfg["targets"]["reason_classes"])
    for c in classes:
        out[f"p_reason_{c}"] = rs[f"p_reason_{c}"].to_numpy(dtype=np.float64)
    for c in classes:
        out[f"p_joint_{c}"] = out["p_fail_final"] * out[f"p_reason_{c}"]
    for r in SHAP_RANKS:
        out[f"shap_top{r}_feature"] = sh[f"shap_top{r}_feature"].astype(str).to_numpy()
        out[f"shap_top{r}_value"] = sh[f"shap_top{r}_value"].astype(str).to_numpy()
        out[f"shap_top{r}_contrib"] = sh[f"shap_top{r}_contrib"].to_numpy(dtype=np.float64)
    return out[[c for c, *_ in score_schema(cfg)]]


def build_labels(cfg: Config, split: str) -> pd.DataFrame:
    lab = load_split(cfg, split, columns=[c for c, *_ in LABEL_COLUMNS]).reset_index(drop=True)
    lab["fail_reason"] = lab["fail_reason"].astype(object).where(lab["fail_reason"].notna(), None)
    return lab


def write_parquet(df: pd.DataFrame, path: Path, meta: dict) -> Path:
    """Parquet with a ``settlefail`` metadata entry (contract version, purpose, split, config
    and git hashes)."""
    table = pa.Table.from_pandas(df, preserve_index=False)
    old = table.schema.metadata or {}
    table = table.replace_schema_metadata({**old, METADATA_KEY: json.dumps(meta).encode()})
    ensure_dir(path.parent)
    pq.write_table(table, path)
    return path


def file_metadata(path: Path) -> dict:
    md = pq.read_schema(path).metadata or {}
    return json.loads(md[METADATA_KEY]) if METADATA_KEY in md else {}


def schema_document(cfg: Config, written: dict[str, dict]) -> dict:
    def cols(spec):
        return [{"name": n, "type": k, "nullable": nl, "description": d} for n, k, nl, d in spec]

    return {
        "contract_version": VERSION,
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
        "mode": cfg.mode,
        "join_key": "trade_id",
        "daily_group_col": cfg["evaluation"]["daily_group_col"],
        "raw_features": "data/processed/full/{split}.parquet (join by trade_id); the 20 model "
        "features are listed in configs/base.yaml (features)",
        "files": {
            "scores_{split}.parquet": {
                "purpose": "decision inputs for Stage 2",
                "columns": cols(score_schema(cfg)),
            },
            "labels_{split}.parquet": {
                "purpose": "evaluation only: never a model input or a Stage 2 decision input",
                "columns": cols(LABEL_COLUMNS),
            },
        },
        "splits": written,
        "calibration": {
            "val_cal": "out-of-fold (5 day-blocked folds), Phase 6 procedure",
            "test": "calibrators refitted on all of val_cal, applied unchanged",
        },
        "routing": "models/routing.json: segment = asset_class x cpty_type, or cold_start",
    }


def export(cfg: Config, splits: tuple[str, ...] | None = None) -> dict:
    """Write the contract files. Test is exported only after the complete test evaluation."""
    lock = phase9.lock_path(cfg)
    lock_info = read_json(lock) if lock.exists() else None
    test_ready = bool(lock_info and lock_info.get("status") == "complete")
    wanted = splits or (SPLITS if test_ready else ("val_cal",))
    if "test" in wanted and not test_ready:
        raise phase9.LockError(
            "The test files are written after the one-time test evaluation is complete "
            "(`evaluate --final`): the labels file reads test labels."
        )
    previous = read_json(schema_path(cfg)) if schema_path(cfg).exists() else {}
    written = dict(previous.get("splits", {}))
    for split in wanted:
        scores = build_scores(cfg, split)
        labels = build_labels(cfg, split)
        if not np.array_equal(scores["trade_id"].to_numpy(), labels["trade_id"].to_numpy()):
            raise ValueError(f"{split}: scores and labels do not line up")
        meta = {
            "contract_version": VERSION,
            "split": split,
            "mode": cfg.mode,
            "config_hash": cfg.hash(),
            **git_info(cfg.root),
        }
        write_parquet(scores, scores_path(cfg, split), {**meta, "purpose": "Stage 2 inputs"})
        write_parquet(
            labels,
            labels_path(cfg, split),
            {**meta, "purpose": "EVALUATION ONLY: never a model or decision input"},
        )
        written[split] = {
            "rows": int(len(scores)),
            "fails": int(labels["failed"].sum()),
            "p_fail_tabpfn_rows": int(scores["p_fail_tabpfn"].notna().sum()),
            "routed_to_tabpfn": int((scores["model_used"] == "tabpfn").sum()),
            "calibration": "out-of-fold" if split == "val_cal" else "refitted on val_cal",
        }
        log.info("Stage 2 contract: %s, %d rows", split, len(scores))
    doc = schema_document(cfg, written)
    write_json(doc, schema_path(cfg))
    folder = stage1_dir(cfg).relative_to(cfg.root).as_posix()
    config_name = cfg.source.name if cfg.source else "?"
    write_text(contract_doc_path(cfg), render_contract(doc, config_name, folder))
    problems = validate_contract(cfg)
    if problems:
        raise ValueError("Stage 2 contract check failed:\n- " + "\n- ".join(problems))
    return {"splits": written, "schema": str(schema_path(cfg)), "test_exported": test_ready}


# --------------------------------------------------------------------------------------
# validate
# --------------------------------------------------------------------------------------
def _kind_ok(series: pd.Series, kind: str) -> bool:
    dt = series.dtype
    if kind == "int":
        return pd.api.types.is_integer_dtype(dt)
    if kind == "float":
        return pd.api.types.is_float_dtype(dt)
    if kind == "datetime":
        return pd.api.types.is_datetime64_any_dtype(dt)
    if kind == "bool":
        return pd.api.types.is_bool_dtype(dt)
    if kind == "string":
        ok = series.dropna().map(lambda v: isinstance(v, str))
        return bool(ok.all())
    return False


def _check_columns(df: pd.DataFrame, spec: list[dict], where: str) -> list[str]:
    problems = []
    names = [c["name"] for c in spec]
    if list(df.columns) != names:
        missing = sorted(set(names) - set(df.columns))
        extra = sorted(set(df.columns) - set(names))
        problems.append(f"{where}: columns differ (missing {missing}, extra {extra}, or order)")
        return problems
    for c in spec:
        s = df[c["name"]]
        if not c["nullable"] and s.isna().any():
            problems.append(f"{where}: {c['name']} has nulls")
        if not _kind_ok(s, c["type"]):
            problems.append(f"{where}: {c['name']} is {s.dtype}, expected {c['type']}")
    return problems


def validate_contract(cfg: Config) -> list[str]:
    """Check every exported file against ``schema.json``; returns the problems (empty = valid)."""
    if not schema_path(cfg).exists():
        return [f"{schema_path(cfg)} not found: run `export-stage2`"]
    doc = read_json(schema_path(cfg))
    spec_scores = doc["files"]["scores_{split}.parquet"]["columns"]
    spec_labels = doc["files"]["labels_{split}.parquet"]["columns"]
    if [c["name"] for c in spec_scores] != [c for c, *_ in score_schema(cfg)]:
        return ["schema.json does not match the contract in the code: rerun export-stage2"]
    classes = list(cfg["targets"]["reason_classes"])
    problems: list[str] = []
    for split in doc.get("splits", {}):
        sp, lp = scores_path(cfg, split), labels_path(cfg, split)
        if not sp.exists() or not lp.exists():
            problems.append(f"{split}: contract files missing")
            continue
        s, lab = pd.read_parquet(sp), pd.read_parquet(lp)
        local = _check_columns(s, spec_scores, f"scores_{split}")
        local += _check_columns(lab, spec_labels, f"labels_{split}")
        problems += local
        if local:
            continue
        if file_metadata(lp).get("purpose", "").split(":")[0] != "EVALUATION ONLY":
            problems.append(f"labels_{split}: not marked evaluation only")
        if not s["trade_id"].is_unique or not np.array_equal(s["trade_id"], lab["trade_id"]):
            problems.append(f"{split}: trade_id not unique or not aligned with the labels")
        if set(s["split"]) != {split}:
            problems.append(f"scores_{split}: split column is not {split!r}")
        probs = [c for c in s.columns if c.startswith(("p_fail_", "p_reason_", "p_joint_"))]
        for c in probs:
            v = s[c].dropna()
            if ((v < 0) | (v > 1)).any():
                problems.append(f"scores_{split}: {c} outside [0, 1]")
        total = s[[f"p_reason_{c}" for c in classes]].sum(axis=1)
        if (total - 1).abs().max() > TOL:
            problems.append(f"scores_{split}: the p_reason_* columns do not sum to 1")
        for c in classes:
            joint = s["p_fail_final"] * s[f"p_reason_{c}"]
            if (s[f"p_joint_{c}"] - joint).abs().max() > TOL:
                problems.append(f"scores_{split}: p_joint_{c} != p_fail_final x p_reason_{c}")
        if not set(s["model_used"]).issubset(MODEL_USED):
            problems.append(f"scores_{split}: model_used outside {MODEL_USED}")
        tab = s["model_used"] == "tabpfn"
        expect = np.where(tab, s["p_fail_tabpfn"], s["p_fail_xgb"])
        if not np.allclose(s["p_fail_final"], expect, rtol=0, atol=TOL, equal_nan=False):
            problems.append(f"scores_{split}: p_fail_final does not follow model_used")
        if not set(lab["failed"].unique()).issubset({0, 1}):
            problems.append(f"labels_{split}: failed is not 0/1")
        if (lab["fail_reason"].notna() != (lab["failed"] == 1)).any():
            problems.append(f"labels_{split}: fail_reason must be set exactly for failed trades")
        if not set(lab["fail_reason"].dropna()).issubset(classes):
            problems.append(f"labels_{split}: unknown fail_reason values")
    return problems


# --------------------------------------------------------------------------------------
# documentation
# --------------------------------------------------------------------------------------
def render_contract(
    doc: dict, config_name: str = "full.yaml", folder: str = "outputs/stage1"
) -> str:
    """docs/stage2_contract.md, generated from schema.json."""

    def table(cols: list[dict]) -> str:
        lines = ["| Column | Type | Null allowed | Meaning |", "|---|---|---|---|"]
        for c in cols:
            nullable = "yes" if c["nullable"] else "no"
            meaning = c["description"].replace("|", "\\|")  # a bare | would split the cell
            lines.append(f"| `{c['name']}` | {c['type']} | {nullable} | {meaning} |")
        return "\n".join(lines)

    splits = doc.get("splits", {})
    split_rows = ["| Split | Trades | Fails | TabPFN scores | Routed to TabPFN | Calibration |"]
    split_rows.append("|---|---|---|---|---|---|")
    for name, s in splits.items():
        split_rows.append(
            f"| {name} | {s['rows']:,} | {s['fails']:,} | {s['p_fail_tabpfn_rows']:,} | "
            f"{s['routed_to_tabpfn']:,} | {s['calibration']} |"
        )
    pending = (
        ""
        if "test" in splits
        else (
            "\nThe test files are written after the one-time test evaluation "
            "(`evaluate --final`, Phase 9), because the labels file reads the test labels.\n"
        )
    )
    scores_cols = doc["files"]["scores_{split}.parquet"]["columns"]
    label_cols = doc["files"]["labels_{split}.parquet"]["columns"]
    return f"""# Stage 2 contract (Stage 1 outputs)

*Generated by `python -m settlefail.cli export-stage2 --config configs/{config_name}` from
`schema.json` next to the files; do not edit by hand. Contract version {doc["contract_version"]},
generated {doc["generated"]} ({doc["mode"]} mode).*

Stage 1 predicts, for every trade, the probability that it fails to settle on the intended date,
P(fail), and the probability of each fail reason given a fail, P(reason | fail), with a short
explanation. Stage 2 (a cost- and capacity-aware action engine) reads these files.

## Files

All files are in `{folder}/`:

| File | Purpose |
|---|---|
| `scores_val_cal.parquet`, `scores_test.parquet` | Decision inputs for Stage 2: one row per trade |
| `labels_val_cal.parquet`, `labels_test.parquet` | **Evaluation only**: outcomes, never a model or decision input |
| `schema.json` | The machine-readable form of this document |

{chr(10).join(split_rows)}
{pending}
## How to use them

- **Join key:** `{doc["join_key"]}`. The raw features are in {doc["raw_features"]}.
- **Daily grouping:** `{doc["daily_group_col"]}`, the same column as every daily top-k metric in
  Stage 1. A daily capacity of k% means the top ⌈k·n⌉ trades of each settlement day.
- **Which probability:** `p_fail_final`, the routed P(fail) (XGBoost, or TabPFN for the segments
  in `outputs/models/routing.json`). `p_fail_lr`, `p_fail_xgb` and `p_fail_tabpfn` are kept for
  comparison.
- **Calibration:** val_cal scores are {doc["calibration"]["val_cal"]}, so they are honest for
  tuning Stage 2 on val_cal; test scores use {doc["calibration"]["test"]}.
- **Thresholds:** the Stage 1 thresholds (F1-max, Youden's J, recall at precision ≥ 0.5) are in
  `outputs/models/thresholds.json`, `tabpfn_calibration.json` and `routing.json`; Stage 2 may set
  its own on val_cal.
- **TabPFN on test:** `p_fail_tabpfn` is null outside the rows TabPFN scored (a fixed uniform
  comparison sample and the routed segments), because of the API quota. `p_fail_final` is never
  null.
- **Reasons:** `p_reason_*` sum to 1 per trade; `p_joint_*` = `p_fail_final` x `p_reason_*`.
- **Labels:** use `labels_*` only to evaluate Stage 2. The test labels are for one final
  evaluation of Stage 2, as in Stage 1.

## Columns of `scores_{{split}}.parquet`

{table(scores_cols)}

## Columns of `labels_{{split}}.parquet`

{table(label_cols)}
"""
