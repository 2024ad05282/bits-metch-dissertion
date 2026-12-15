"""File helpers: JSON, hashes, tables (CSV + markdown) and figures (PNG + SVG)."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_P_COL = re.compile(r"(^p$|^p_|_p$|p_value|pvalue|^q_|_q$|p_holm|p_bh)", re.IGNORECASE)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if math.isnan(obj) else float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def write_json(obj: Any, path: Path) -> Path:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=_json_default, ensure_ascii=False)
    return path


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_text(path: Path, text: str) -> Path:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")
    return path


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------
def is_p_col(name: str) -> bool:
    """True for p-value / q-value columns, which are shown in scientific notation."""
    return bool(_P_COL.search(str(name)))


def format_cell(value: Any, col: str = "", digits: int = 4) -> str:
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        if math.isnan(value):
            return ""
        if is_p_col(col):
            return f"{value:.3g}" if value >= 1e-300 else "<1e-300"
        return f"{value:.{digits}f}"
    if isinstance(value, (pd.Timestamp,)):
        return value.strftime("%Y-%m-%d")
    return str(value)


def df_to_markdown(df: pd.DataFrame, index: bool = False, digits: int = 4) -> str:
    """Render a DataFrame as a GitHub markdown table (no extra dependency)."""
    frame = df.reset_index() if index else df
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in frame.itertuples(index=False):
        cells = [
            format_cell(v, c, digits).replace("|", "\\|") for v, c in zip(row, cols, strict=True)
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def round_for_csv(df: pd.DataFrame, digits: int = 4) -> pd.DataFrame:
    """Round float columns to ``digits`` decimals; p-value columns keep full precision."""
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]) and not is_p_col(str(col)):
            out[col] = out[col].round(digits)
    return out


def save_table(
    df: pd.DataFrame, name: str, out_dir: Path, index: bool = False, digits: int = 4
) -> tuple[Path, Path]:
    """Save ``df`` as ``<name>.csv`` and ``<name>.md`` in ``out_dir``."""
    ensure_dir(out_dir)
    csv_path = out_dir / f"{name}.csv"
    md_path = out_dir / f"{name}.md"
    round_for_csv(df, digits).to_csv(csv_path, index=index, encoding="utf-8")
    md_path.write_text(df_to_markdown(df, index=index, digits=digits), encoding="utf-8")
    return csv_path, md_path


def read_table(name: str, out_dir: Path) -> pd.DataFrame:
    return pd.read_csv(out_dir / f"{name}.csv")


def fmt_ci(est: float, lo: float, hi: float, digits: int = 4) -> str:
    """Format an estimate with its CI as ``0.4123 [0.4011, 0.4240]``."""
    if est is None or (isinstance(est, float) and math.isnan(est)):
        return ""
    return f"{est:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def save_figure(fig: Any, name: str, out_dir: Path, dpi: int = 300) -> tuple[Path, Path]:
    """Save a matplotlib figure as PNG (300 dpi) and SVG with a stable name, then close it."""
    import matplotlib.pyplot as plt

    ensure_dir(out_dir)
    png = out_dir / f"{name}.png"
    svg = out_dir / f"{name}.svg"
    fig.savefig(png, dpi=dpi, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    return png, svg


def relpath(path: Path, start: Path) -> str:
    """POSIX-style relative path for markdown links."""
    import os

    return Path(os.path.relpath(path, start)).as_posix()


def chunked(seq: Iterable[Any], size: int) -> Iterable[list[Any]]:
    buf: list[Any] = []
    for item in seq:
        buf.append(item)
        if len(buf) == size:
            yield buf
            buf = []
    if buf:
        yield buf
