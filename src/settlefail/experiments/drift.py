"""Phase 10, drift: does refreshing the data each test month help, and whom?

Settings per test month m (time-respecting; a trade's outcome counts as known once its
settlement date has passed):

- **static, full train:** the frozen Phase 4 XGBoost and the Phase 9 headline TabPFN
  (``full_train`` context), the main models;
- **static, recent:** the latest ``drift_context_rows`` trades whose outcome was known before the
  first test month started (mostly val_cal), used unchanged for every month;
- **rolling:** the latest ``drift_context_rows`` trades whose outcome was known before month m
  started, refreshed every month (it takes in earlier test months as their outcomes become
  known). In the first month it equals static, recent.

For the recent and rolling settings XGBoost is refitted on exactly the TabPFN context rows, with
the Phase 4 settings (no new tuning: no later validation data exists at that time), so each
TabPFN-vs-XGBoost comparison is equal data. The contexts have no random draw, so seeds do not
apply. Evaluation: the month's trades in the test comparison sample.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from settlefail.config import Config
from settlefail.data.load import load_split
from settlefail.eda import plots
from settlefail.experiments import common as c
from settlefail.features.preprocess import get_model_inputs
from settlefail.utils.io import read_json, save_figure, save_table

log = logging.getLogger(__name__)

EXP = "drift"
SETTINGS = ("static_full", "static_recent", "rolling")
SETTING_LABELS = {
    "static_full": "static, full train",
    "static_recent": "static, recent",
    "rolling": "rolling (refreshed monthly)",
}
SETTING_STYLES = {"static_full": (0, (1, 1.5)), "static_recent": (0, (4, 2)), "rolling": "-"}


def context_rows(cfg: Config) -> int:
    return int(cfg["experiments"]["drift_context_rows"])


def load_pool(cfg: Config) -> pd.DataFrame:
    """Every labelled trade of every split, in one frame (contexts are cut from it by date)."""
    cols = c.study_columns(cfg)
    parts = []
    for split in ("train", "val_tune", "val_cal", "test"):
        part = load_split(cfg, split, columns=cols)
        part["split"] = split
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def month_starts(study: c.Study) -> dict[int, pd.Timestamp]:
    s = study.sample
    first = s.groupby("month_idx")["trade_date"].min().sort_index()
    return {int(m): pd.Timestamp(d).to_period("M").start_time for m, d in first.items()}


def contexts(study: c.Study, pool: pd.DataFrame) -> dict[int, np.ndarray]:
    """Pool positions of the latest known trades before each test month starts."""
    group = study.cfg["evaluation"]["daily_group_col"]
    order = np.lexsort(
        (pool["trade_id"].to_numpy(), pool["trade_date"].to_numpy(), pool[group].to_numpy())
    )
    settle = pool[group].to_numpy()[order]
    n = context_rows(study.cfg)
    out = {}
    for m, start in month_starts(study).items():
        known = order[settle < np.datetime64(start)]
        if len(known) < n:
            raise c.StudyError(f"Only {len(known):,} known trades before month {m}")
        out[m] = np.sort(known[-n:])
    return out


def tabpfn_plan(study: c.Study, pool: pd.DataFrame, X_pool: pd.DataFrame):
    ctx = contexts(study, pool)
    months = sorted(ctx)
    n = context_rows(study.cfg)
    m_idx = study.sample["month_idx"].to_numpy()
    frames = {"test": study.X_test}
    for m in months[1:]:
        frames[f"month_{m}"] = study.X_test[m_idx == m].reset_index(drop=True)
    target = study.cfg["targets"]["binary"]
    data = c.api_data(X_pool, pool[target].to_numpy(dtype=np.int8), frames)
    jobs = [c.api_job(f"drift_recent_{n}", "drift", ctx[months[0]], "test", len(study.y_test))]
    jobs += [
        c.api_job(
            f"drift_rolling_{n}_m{m}", "drift", ctx[m], f"month_{m}", int((m_idx == m).sum())
        )  # fmt: skip
        for m in months[1:]
    ]
    return jobs, data, ctx


def run(cfg: Config, *, quote_only: bool = False) -> dict:
    study = c.load_study(cfg)
    pool = load_pool(cfg)
    X_pool = get_model_inputs(pool, cfg)
    jobs, data, ctx = tabpfn_plan(study, pool, X_pool)
    api = c.run_api(cfg, EXP, jobs, data, quote_only=quote_only)
    if quote_only:
        return {"quote_only": True, "tabpfn": api.info}
    if not api.complete:
        return {"complete": False, "tabpfn": api.info, "stopped": api.info.get("stopped")}

    target, group = cfg["targets"]["binary"], cfg["evaluation"]["daily_group_col"]
    y_pool = pool[target].to_numpy(dtype=np.int8)
    n = context_rows(cfg)
    months = sorted(ctx)
    m_idx = study.sample["month_idx"].to_numpy()
    phase4 = c.xgb_settings(read_json(cfg.models_dir / "xgb_best_params.json"))
    seed = int(cfg.seed)

    def xgb_fit(name: str, rows: np.ndarray, frames: dict) -> c.Fit:
        return c.fit_local(
            study, EXP, name, "xgb", rows, frames, seed, pool=(X_pool, y_pool), params=phase4
        )

    recent_xgb = xgb_fit(f"xgb_recent_{n}", ctx[months[0]], {"test": study.X_test})
    recent_tab = api.p(f"drift_recent_{n}")
    p9 = study.phase9
    B, ci, _ = c.ci_settings(cfg)
    rows, comps, ctx_rows = [], [], []
    for m in months:
        mask = m_idx == m
        if m == months[0]:
            roll_xgb, roll_tab = recent_xgb.scores["test"][mask], recent_tab[mask]
        else:
            frame = study.X_test[mask].reset_index(drop=True)
            roll_xgb = xgb_fit(f"xgb_rolling_{n}_m{m}", ctx[m], {"month": frame}).scores["month"]
            roll_tab = api.p(f"drift_rolling_{n}_m{m}")
        groups = {
            "xgb@static_full": {0: p9["p_fail_xgb_raw"].to_numpy()[mask]},
            "tabpfn@static_full": {0: p9["p_fail_tabpfn_raw"].to_numpy()[mask]},
            "xgb@static_recent": {0: recent_xgb.scores["test"][mask]},
            "tabpfn@static_recent": {0: recent_tab[mask]},
            "xgb@rolling": {0: roll_xgb},
            "tabpfn@rolling": {0: roll_tab},
        }
        aggs = c.evaluate_groups(cfg, study.eval_set(np.flatnonzero(mask)), groups, topk=[0.01])
        for g, a in aggs.items():
            model, setting = g.split("@")
            for r in c.metric_rows({g: a}, ["pr_auc", "top1_capture", "brier"], ci):
                r.pop("group")
                rows.append(
                    {
                        "month": m,
                        "model": model,
                        "setting": setting,
                        "test_trades": int(mask.sum()),
                        "test_fails": int(study.y_test[mask].sum()),
                        **r,
                    }
                )
        # (A, B, data): TabPFN vs XGBoost on the same rows, then each model's own settings
        pairs = [
            ("tabpfn@rolling", "xgb@rolling", "equal data"),
            ("tabpfn@static_full", "xgb@static_full", "equal data"),
            ("tabpfn@rolling", "tabpfn@static_full", "same model, other data"),
            ("xgb@rolling", "xgb@static_full", "same model, other data"),
        ]
        if m != months[0]:
            pairs += [
                ("tabpfn@rolling", "tabpfn@static_recent", "same model, other data"),
                ("xgb@rolling", "xgb@static_recent", "same model, other data"),
            ]
        for a, b, data_label in pairs:
            for metric in ("pr_auc", "brier"):
                comps.append(
                    c.diff_row(
                        aggs[a],
                        aggs[b],
                        metric,
                        ci,
                        month=m,
                        model_a=a,
                        model_b=b,
                        data=data_label,
                        family=(
                            "TabPFN vs XGBoost"
                            if data_label == "equal data"
                            else "settings within a model"
                        ),
                    )  # fmt: skip
                )
        cr = ctx[m]
        ctx_rows.append(
            {
                "month": m,
                "month_start": str(month_starts(study)[m].date()),
                "context_rows": int(len(cr)),
                "context_fail_share": float(y_pool[cr].mean()),
                "first_settle_date": str(pd.Timestamp(pool[group].iloc[cr].min()).date()),
                "last_settle_date": str(pd.Timestamp(pool[group].iloc[cr].max()).date()),
                **{
                    f"rows_from_{sp}": int((pool["split"].iloc[cr] == sp).sum())
                    for sp in ("train", "val_tune", "val_cal", "test")
                },
                "test_month_fail_share": float(study.y_test[mask].mean()),
            }
        )
        log.info("Drift: month %d done", m)

    metrics = pd.DataFrame(rows)
    save_table(metrics, c.table_name(EXP, "metrics"), cfg.tables_dir)
    # primary: Holm over the whole table, as planned (D-036/D-039); beside it the D-038 families
    comps = c.holm_planned_and_grouped(pd.DataFrame(comps), cfg, by="family")
    save_table(comps, c.table_name(EXP, "comparisons"), cfg.tables_dir)
    save_table(pd.DataFrame(ctx_rows), c.table_name(EXP, "contexts"), cfg.tables_dir)
    _figure(cfg, metrics)
    summary = {
        "complete": True,
        "context_rows": n,
        "months": months,
        "xgb_settings": "Phase 4 settings, refitted on the context rows",
        "bootstrap_B": B,
        "tabpfn": {k: v for k, v in api.info.items() if k != "stopped"},
    }
    c.save_summary(cfg, EXP, summary)
    return summary


def _figure(cfg: Config, metrics: pd.DataFrame) -> None:
    panels = [("pr_auc", "PR-AUC"), ("top1_capture", "Top-1% capture"), ("brier", "Brier (raw)")]
    fig, axes = plots.new_figure(11.5, 3.8, ncols=3)
    months = sorted(metrics["month"].unique())
    x = np.arange(len(months))
    for ax, (m, title) in zip(axes, panels, strict=True):
        part = metrics[metrics["metric"] == m]
        for model in ("xgb", "tabpfn"):
            for setting in SETTINGS:
                d = part[(part["model"] == model) & (part["setting"] == setting)]
                d = d.set_index("month").reindex(months)
                ax.plot(
                    x,
                    d["estimate"],
                    color=plots.MODEL_COLORS[model],
                    linestyle=SETTING_STYLES[setting],
                    marker="o",
                    markersize=3.5 if setting != "rolling" else 5,
                    linewidth=1.2 if setting != "rolling" else 2,
                    label=f"{plots.MODEL_LABELS[model]}, {SETTING_LABELS[setting]}",
                )
        ax.set_xticks(x, [f"month {mm}" for mm in months])
        ax.set_title(title)
    axes[0].set_ylabel("test comparison sample, per month")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 1.12), ncols=3,
               frameon=False)  # fmt: skip
    fig.tight_layout()
    save_figure(fig, c.figure_name(EXP), cfg.figures_dir)
