"""Stage 2 Phase 1: the generated assumptions document and the day counts."""

from __future__ import annotations

import pytest

from settlefail.stage2 import docs, io
from settlefail.stage2.config import load_stage2_config


@pytest.fixture(scope="module")
def cfg2():
    return load_stage2_config("configs/dev.yaml")


def test_every_assumption_row_has_a_source_and_unit(cfg2):
    rows = docs.assumption_rows(cfg2)
    assert (rows["source"].str.len() > 0).all()
    assert (rows["unit"].str.len() > 0).all()
    params = set(rows["parameter"])
    for ac in cfg2["data"]["categories"]["asset_class"]:
        assert f"penalty_rate_bp_per_day.{ac}" in params
    for a in cfg2["stage2"]["actions"]:
        assert f"action_params.{a}.hours" in params
    assert len([p for p in params if p.startswith("effectiveness.")]) == 16


def test_sensitivity_range_is_plus_minus_half_and_capped(cfg2):
    rows = docs.assumption_rows(cfg2).set_index("parameter")
    assert rows.loc["penalty_rate_bp_per_day.equity", "range"] == "0.5 – 1.5"
    assert rows.loc["days_late_by_reason.shortfall", "range"] == "1.5 – 4.5"
    assert rows.loc["effectiveness.fix_ssi.ssi_problem", "range"].startswith("0.425 – 1")
    assert rows.loc["action_params.fix_ssi.hours", "range"] == "—"


def test_rendered_doc_carries_the_caveat_and_hash(cfg2):
    text = docs.render_assumptions(cfg2)
    assert "simulated expected values" in text
    assert "Config file hash" in text
    assert "[STUDENT] check EUR-Lex" in text


def test_day_counts_cover_every_trade(cfg2):
    if not io.features_file(cfg2, "val_cal").exists():
        pytest.skip("processed data not present")
    df = io.load_period(cfg2, "s2_tune")
    days = io.day_counts(df)
    assert days["n_day"].sum() == len(df)
    assert len(days) == int(cfg2["stage2"]["dev"]["days_per_period"])
