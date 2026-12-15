"""Smoke tests: the package imports, configs load and the CLI runs."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

import settlefail
from settlefail.cli import app
from settlefail.config import deep_merge, load_config


def test_package_imports() -> None:
    assert settlefail.__version__


def test_configs_inherit_from_base(dev_cfg, full_cfg) -> None:
    assert dev_cfg.mode == "dev" and full_cfg.mode == "full"
    assert dev_cfg["evaluation"]["bootstrap_B"] == 200
    assert full_cfg["evaluation"]["bootstrap_B"] == 1000
    assert dev_cfg["xgb"]["optuna_trials"] == 15 and full_cfg["xgb"]["optuna_trials"] == 60
    # dev results never overwrite full results
    assert dev_cfg.outputs_dir != full_cfg.outputs_dir
    assert dev_cfg.reports_dir != full_cfg.reports_dir
    assert dev_cfg.processed_dir.name == "dev" and full_cfg.processed_dir.name == "full"


def test_config_hash_is_stable(dev_cfg) -> None:
    assert dev_cfg.hash() == load_config(dev_cfg.source).hash()


def test_deep_merge_keeps_unrelated_keys() -> None:
    merged = deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 5}})
    assert merged == {"a": {"b": 5, "c": 2}}


def test_config_rejects_forbidden_feature(tmp_path) -> None:
    from settlefail.config import _validate

    data = load_config().to_dict()
    data["features"]["numeric"] = [*data["features"]["numeric"][:-1], "notional"]
    with pytest.raises(ValueError):
        _validate(data)


def test_setup_check_runs() -> None:
    result = CliRunner().invoke(app, ["setup-check", "--config", "configs/dev.yaml",
                                      "--no-write-report"])
    assert result.exit_code == 0, result.output
