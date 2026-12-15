"""Smoke test: the whole Phase 2 audit and its report run end to end on synthetic data."""

from __future__ import annotations

from settlefail.audit.audit import run_audit
from settlefail.config import Config
from settlefail.data.load import SPLITS, split_path
from settlefail.evaluation.report import build_audit_report


def test_audit_and_report_run_on_synthetic_splits(tmp_path, dev_cfg, make_trades) -> None:
    cfg = Config(dev_cfg.to_dict(), root=tmp_path)  # every path now lives under tmp_path
    starts = {
        "train": "2024-01-02",
        "val_tune": "2025-05-01",
        "val_cal": "2025-07-01",
        "test": "2025-09-01",
    }
    for i, split in enumerate(SPLITS):
        path = split_path(cfg, split)
        path.parent.mkdir(parents=True, exist_ok=True)
        make_trades(n=600, seed=i, start=starts[split]).to_parquet(path, index=False)

    summary = run_audit(cfg)
    assert summary["rows"] == {s: 600 for s in SPLITS}
    assert summary["leakage_flags"] == []  # random features cannot predict random labels
    assert set(summary["pit_lag_peaks"]) == {"cpty_fail_rate_30d", "security_fail_rate_30d"}

    report = build_audit_report(cfg)
    text = report.read_text(encoding="utf-8")
    for n in range(1, 10):
        assert f"\n## {n}. " in text
    for name in ("audit_drift_psi", "audit_psi_by_month", "audit_pit_lag_profile"):
        assert (cfg.figures_dir / f"{name}.png").exists()
        assert (cfg.figures_dir / f"{name}.svg").exists()
