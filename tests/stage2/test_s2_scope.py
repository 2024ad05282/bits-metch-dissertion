"""Stage 2 Phase 0: config merge, scope guard (spec rule 4) and label firewall basics."""

from __future__ import annotations

import pandas as pd
import pytest
from typer.testing import CliRunner

from settlefail.config import Config, load_config
from settlefail.stage2 import io
from settlefail.stage2.config import load_stage2_config, validate_stage2

ROOT_CFG = "configs/dev.yaml"


@pytest.fixture(scope="module")
def cfg2():
    return load_stage2_config(ROOT_CFG)


def _with_scope(cfg: Config, scope: str) -> Config:
    data = cfg.to_dict()
    data["stage2"]["scope"] = scope
    return Config(data, source=cfg.source, root=cfg.root)


def test_stage2_config_merges_under_the_mode_config(cfg2):
    full = load_stage2_config("configs/full.yaml")
    assert cfg2["stage2"]["scope"] == "midterm"
    assert cfg2["stage2"]["stats"]["bootstrap_B"] == 200  # dev override
    assert cfg2["stage2"]["multiclass_xgb"]["optuna_trials"] == 5
    assert full["stage2"]["stats"]["bootstrap_B"] == 1000
    assert full["stage2"]["multiclass_xgb"]["optuna_trials"] == 20
    # Stage 1 configs never see configs/stage2.yaml (only dev.yaml's small override block)
    assert "stage2" not in load_config("configs/full.yaml")
    assert "scope" not in load_config(ROOT_CFG).get("stage2", {})


@pytest.mark.parametrize(
    "path",
    [
        ("penalty_rate_bp_per_day", "etf", "source"),
        ("days_late_by_reason", "other", "source"),
        ("sources", "effectiveness"),
    ],
)
def test_every_assumption_needs_a_source(cfg2, path):
    data = cfg2.to_dict()
    node = data["stage2"]
    for key in path[:-1]:
        node = node[key]
    node.pop(path[-1])
    with pytest.raises(ValueError, match="source"):
        validate_stage2(data)


def test_bad_effectiveness_and_scope_are_refused(cfg2):
    data = cfg2.to_dict()
    data["stage2"]["effectiveness"]["fix_ssi"]["ssi_problem"] = 1.2
    with pytest.raises(ValueError, match="effectiveness"):
        validate_stage2(data)
    data = cfg2.to_dict()
    data["stage2"]["scope"] = "everything"
    with pytest.raises(ValueError, match="scope"):
        validate_stage2(data)


@pytest.mark.parametrize("period", ["s2_holdout", "test"])
def test_scope_guard_refuses_final_periods(cfg2, period):
    with pytest.raises(io.ScopeError, match="final"):
        io.check_period(cfg2, period)
    with pytest.raises(io.ScopeError):
        io.load_period(cfg2, period)  # refused before any file is opened
    with pytest.raises(io.ScopeError):
        io.load_labels(cfg2, period, trade_ids=[1, 2, 3])
    with pytest.raises(io.ScopeError):
        io.check_cli_period(cfg2, period)


@pytest.mark.parametrize("period", ["train", "val_tune", "s2_tune"])
def test_scope_guard_allows_midterm_periods(cfg2, period):
    io.check_period(cfg2, period)


def test_cli_periods_are_s2_tune_only_in_midterm(cfg2):
    assert io.allowed_cli_periods(cfg2) == ("s2_tune",)
    with pytest.raises(io.ScopeError):
        io.check_cli_period(cfg2, "train")
    final = _with_scope(cfg2, "final")
    for p in ("s2_tune", "s2_holdout", "test"):
        io.check_cli_period(final, p)  # the full Stage 2 spec opens them
    with pytest.raises(io.ScopeError):
        io.check_period(cfg2, "val_cal")  # a Stage 1 split name is not a Stage 2 period


@pytest.mark.parametrize("period", ["test", "s2_holdout"])
def test_cli_refuses_final_periods(period):
    from settlefail.cli import app

    for cmd in ("stage2-engine", "stage2-simulate"):
        res = CliRunner().invoke(app, [cmd, "--period", period, "--config", ROOT_CFG])
        assert res.exit_code == 3, res.output


def test_label_firewall_raises_on_any_label_column():
    clean = pd.DataFrame({"trade_id": [1], "p_fail_final": [0.1]})
    io.assert_no_labels(clean)
    for col in io.LABEL_COLUMNS:
        with pytest.raises(io.LabelFirewallError):
            io.assert_no_labels(clean.assign(**{col: [0]}))


def test_period_months_follow_the_spec(cfg2):
    assert io.period_split(cfg2, "s2_tune") == ("val_cal", (19, 19))
    assert io.period_split(cfg2, "s2_holdout") == ("val_cal", (20, 20))
    assert io.period_split(cfg2, "test") == ("test", (21, 24))
    assert io.period_split(cfg2, "train") == ("train", (1, 16))
    assert io.period_split(cfg2, "val_tune") == ("val_tune", (17, 18))


def _contract_present(cfg) -> bool:
    return (
        all(p.exists() for p in io.contract_files(cfg))
        and io.features_file(cfg, "val_cal").exists()
    )


def test_load_period_on_real_data_has_no_labels(cfg2):
    if not _contract_present(cfg2):
        pytest.skip("Stage 1 contract not present")
    df = io.load_period(cfg2, "s2_tune")  # dev mode: the first 5 settlement days
    assert not set(io.LABEL_COLUMNS) & set(df.columns)
    assert set(df["month_idx"]) == {19}
    assert df[io.day_col(cfg2)].dt.normalize().nunique() == 5
    assert set(io.feature_names(cfg2)) <= set(df.columns)
    lab = io.load_labels(cfg2, "s2_tune", df["trade_id"].to_numpy())
    assert (lab["trade_id"].to_numpy() == df["trade_id"].to_numpy()).all()
    assert ((lab["failed"] == 1) == lab["fail_reason"].notna()).all()
