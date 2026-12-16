"""Shared figure style and small plotting helpers.

Colours follow a validated reference palette: categorical hues are used in a fixed order and
never cycled; magnitude uses one blue ramp (light -> dark); signed values (correlations) use a
blue <-> red diverging map with a grey midpoint. Marks are thin, grids are solid hairlines, and
there is never a second y-axis. Every figure has a CSV/markdown table twin in reports/tables.
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib

matplotlib.use("Agg")  # headless: figures are only saved to files

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

# categorical slots, fixed order (light surface)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
NEUTRAL = "#efefef"
CRITICAL = "#dc3c3d"  # status colour, used only for flags (always with a text label)

SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff", *BLUE_RAMP])
DIV_CMAP = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#0e3d7e", "#338ced", NEUTRAL, "#ec4647", "#a32020"]
)

# fixed colours per entity, so an entity keeps its colour in every figure
SPLIT_COLORS = {
    "train": PALETTE[0],
    "val_tune": PALETTE[1],
    "val_cal": PALETTE[2],
    "test": PALETTE[3],
}
OUTCOME_COLORS = {"settled": PALETTE[0], "failed": PALETTE[1]}
REASON_COLORS = {
    "ssi_problem": PALETTE[0],
    "shortfall": PALETTE[1],
    "unmatched": PALETTE[2],
    "other": PALETTE[3],
}
# models keep one colour in every results figure; the no-skill baseline is a neutral grey
NO_SKILL_GREY = "#8c8c8c"
MODEL_COLORS = {
    "lr": PALETTE[0],
    "xgb": PALETTE[1],
    "tabpfn": PALETTE[2],
    "routed": PALETTE[3],
    # same model as "tabpfn", another context: same hue, told apart by a dashed line (no fifth
    # hue passes the all-pairs colour-vision check next to lr, xgb and tabpfn)
    "tabpfn_best": PALETTE[2],
    "no_skill": NO_SKILL_GREY,
}
MODEL_LINESTYLES = {"tabpfn_best": (0, (4, 2))}
MODEL_LABELS = {
    "no_skill": "No-skill",
    "lr": "Logistic regression",
    "xgb": "XGBoost",
    "tabpfn": "TabPFN",
    "routed": "Routed",
    "tabpfn_best": "TabPFN, best selected context",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial", "sans-serif"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.titlelocation": "left",
            "axes.labelsize": 9,
            "axes.labelcolor": INK_2,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "lines.linewidth": 2,
            "lines.markersize": 4,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "svg.fonttype": "none",
        }
    )


def new_figure(width: float = 7.0, height: float = 4.0, nrows: int = 1, ncols: int = 1, **kw):
    apply_style()
    return plt.subplots(nrows, ncols, figsize=(width, height), **kw)


def hbar_ci(
    ax,
    labels: Sequence[str],
    values: Sequence[float],
    lo: Sequence[float] | None = None,
    hi: Sequence[float] | None = None,
    color: str = PALETTE[0],
    highlight: Sequence[bool] | None = None,
    height: float = 0.6,
) -> None:
    """Horizontal bars (one series, one colour) with optional CI whiskers.

    ``highlight`` marks flagged rows with the critical colour and a text label.
    """
    y = np.arange(len(labels))
    colors = [
        CRITICAL if (highlight is not None and highlight[i]) else color for i in range(len(labels))
    ]
    ax.barh(y, values, height=height, color=colors, edgecolor="white", linewidth=1)
    if lo is not None and hi is not None:
        v = np.asarray(values, dtype=float)
        err = np.vstack([v - np.asarray(lo, float), np.asarray(hi, float) - v])
        ax.errorbar(
            v, y, xerr=np.clip(err, 0, None), fmt="none", ecolor=INK, elinewidth=0.8, capsize=2
        )
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)


def plain_log_axis(ax, axis: str = "x", subs: tuple[float, ...] = (1.0,), formatter=None) -> None:
    """Log scale with plain-number tick labels (0.001, 0.01 ... or 1, 2, 5, 10) instead of
    powers of ten; ``subs`` picks the labelled multiples within each decade and ``formatter``
    (value -> text) replaces the default ``{:g}`` labels, e.g. ``compact_number`` for 1k, 2m."""
    ax.set_xscale("log") if axis == "x" else ax.set_yscale("log")
    target = ax.xaxis if axis == "x" else ax.yaxis
    target.set_major_locator(LogLocator(base=10, subs=subs))
    fmt = formatter or (lambda v: f"{v:g}")
    target.set_major_formatter(FuncFormatter(lambda v, _: fmt(v)))
    target.set_minor_formatter(NullFormatter())


def add_headroom(ax, n_rows: int, extra: float = 0.9) -> None:
    """Free space above the first bar of a horizontal bar chart (inverted y axis), so the label
    of a reference line drawn at the top never overlaps a bar."""
    ax.set_ylim(n_rows - 0.5, -0.5 - extra)


def reference_line(ax, value: float, label: str, axis: str = "x") -> None:
    """A solid, thin reference line in secondary ink, labelled (never dashed)."""
    if axis == "x":
        ax.axvline(value, color=INK_2, linewidth=0.9)
        ax.annotate(
            label,
            xy=(value, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(3, -2),
            textcoords="offset points",
            va="top",
            fontsize=7,
            color=INK_2,
        )
    else:
        ax.axhline(value, color=INK_2, linewidth=0.9)
        ax.annotate(
            label,
            xy=(1.0, value),
            xycoords=("axes fraction", "data"),
            xytext=(-3, 3),
            textcoords="offset points",
            ha="right",
            fontsize=7,
            color=INK_2,
        )


def grouped_hbars(
    ax,
    labels: Sequence[str],
    series: dict[str, Sequence[float]],
    colors: dict[str, str],
    errors: dict[str, tuple[Sequence[float], Sequence[float]]] | None = None,
    legend: bool = True,
) -> None:
    """Grouped horizontal bars: one colour per series (fixed per entity), legend above.

    ``errors`` maps a series name to its (lower, upper) CI bounds, drawn as thin whiskers.
    """
    n = len(series)
    y = np.arange(len(labels))
    h = 0.8 / n
    for i, (name, vals) in enumerate(series.items()):
        yy = y + (i - (n - 1) / 2) * h
        ax.barh(
            yy,
            vals,
            height=h * 0.92,
            color=colors[name],
            label=name,
            edgecolor="white",
            linewidth=0.5,
        )
        if errors is not None and name in errors:
            v = np.asarray(vals, dtype=float)
            lo, hi = (np.asarray(b, dtype=float) for b in errors[name])
            err = np.clip(np.vstack([v - lo, hi - v]), 0, None)
            ax.errorbar(v, yy, xerr=err, fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.5)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    if legend:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=n, frameon=False)


def stacked_hbars(
    ax, labels: Sequence[str], shares: dict[str, Sequence[float]], colors: dict[str, str]
) -> None:
    """100% stacked horizontal bars (part-to-whole), segments separated by a white gap."""
    y = np.arange(len(labels))
    left = np.zeros(len(labels))
    for name, vals in shares.items():
        v = np.nan_to_num(np.asarray(vals, dtype=float))
        ax.barh(
            y,
            v,
            left=left,
            height=0.62,
            color=colors[name],
            label=name,
            edgecolor="white",
            linewidth=1,
        )
        left += v
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)


def compact_number(value: float, _pos=None) -> str:
    """Compact tick label for amounts and counts: 1k, 2.5m, 1bn."""
    for div, suffix in ((1e9, "bn"), (1e6, "m"), (1e3, "k")):
        if abs(value) >= div:
            return f"{value / div:g}{suffix}"
    return f"{value:g}"


def heatmap(
    ax,
    matrix: np.ndarray,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    cmap=SEQ_CMAP,
    vmin: float | None = None,
    vmax: float | None = None,
    fmt: str = "{:.2f}",
    annotate: bool = True,
    cbar_label: str = "",
    annotate_min: float | None = None,
    rotate_x: int = 90,
):
    """Heatmap with optional cell labels. ``annotate_min`` labels only cells >= that value
    (selective labels); values above ``vmax`` saturate and the colour bar shows an arrow."""
    im = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(col_labels)), col_labels, rotation=rotate_x)
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    lo = vmin if vmin is not None else np.nanmin(matrix)
    hi = vmax if vmax is not None else np.nanmax(matrix)
    if annotate or annotate_min is not None:
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                v = matrix[i, j]
                if np.isnan(v) or (annotate_min is not None and v < annotate_min):
                    continue
                frac = (min(v, hi) - lo) / (hi - lo) if hi > lo else 0
                dark = frac > 0.6 if cmap is SEQ_CMAP else abs(v) > 0.6 * max(abs(lo), abs(hi))
                ax.text(
                    j,
                    i,
                    fmt.format(v),
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="white" if dark else INK,
                )
    extend = "max" if np.nanmax(matrix) > hi else "neither"
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.03, pad=0.02, extend=extend)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=7, colors=INK_2)
    if cbar_label:
        cbar.set_label(cbar_label, color=INK_2, fontsize=8)
    return im
