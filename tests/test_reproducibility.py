"""stage1-v1.1: run manifests record the code a run started with (D-040), the runtime table
ignores ``report`` runs, and the planned Holm family is the primary one (D-039)."""

from __future__ import annotations

import json
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

import settlefail.utils.manifest as manifest
from settlefail.config import Config
from settlefail.evaluation.summary import runtime_table
from settlefail.experiments import common as c
from settlefail.utils.system import git_state


def _cfg(dev_cfg, root) -> Config:
    return Config(dev_cfg.to_dict(), root=root)


def test_manifest_records_git_state_at_the_start(dev_cfg, tmp_path, monkeypatch) -> None:
    start = {
        "git_hash": "a" * 40,
        "git_dirty": True,
        "git_changed_count": 1,
        "git_changed_files": ["M src/x.py"],
        "code_diff_sha256": "f" * 64,
    }
    monkeypatch.setattr(manifest, "git_state", lambda root: dict(start))
    monkeypatch.setattr(manifest, "git_info", lambda root: {"git_hash": "b" * 40, "git_dirty": 1})
    cfg = _cfg(dev_cfg, tmp_path)
    with manifest.RunContext(cfg, "report") as run:
        folder = run.dir
    m = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert m["git_hash"] == "a" * 40 and m["code_diff_sha256"] == "f" * 64
    assert m["git_recorded_at"] == "start"
    assert m["git_at_end"] == {"git_hash": "b" * 40, "git_dirty": 1}


@pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
def test_git_state_hashes_uncommitted_code_only(tmp_path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)  # no commit is made
    (tmp_path / "src").mkdir()
    code = tmp_path / "src" / "a.py"
    code.write_text("x = 1\n", encoding="utf-8")
    first = git_state(tmp_path)
    assert first["git_dirty"] and first["git_changed_count"] == 1
    assert any(line.endswith("src/a.py") for line in first["git_changed_files"])
    (tmp_path / "notes.txt").write_text("not code\n", encoding="utf-8")
    second = git_state(tmp_path)
    assert second["git_changed_count"] == 2
    assert second["code_diff_sha256"] == first["code_diff_sha256"]  # only code enters the hash
    code.write_text("x = 2\n", encoding="utf-8")
    assert git_state(tmp_path)["code_diff_sha256"] != first["code_diff_sha256"]


def test_runtime_table_ignores_report_runs(dev_cfg, tmp_path) -> None:
    cfg = _cfg(dev_cfg, tmp_path)
    for i, command in enumerate(["audit", "report", "report"]):
        d = cfg.outputs_dir / "runs" / f"2026121{i}-000000_{command}"
        d.mkdir(parents=True)
        m = {"command": command, "mode": cfg.mode, "status": "ok", "duration_s": 60.0}
        (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    table = runtime_table(cfg)
    assert list(table["command"]) == ["audit"]


def _comparisons(n_per_family: int, families: int, p: float = 0.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "family": np.repeat([f"f{i}" for i in range(families)], n_per_family),
            "test": "paired bootstrap",
            "p": p,
        }
    )


def _with_B(cfg: Config, B: int) -> Config:
    data = cfg.to_dict()
    data["evaluation"]["bootstrap_B"] = B
    return Config(data, root=cfg.root)


def test_planned_family_needs_enough_replicates(dev_cfg) -> None:
    df = _comparisons(18, 3)  # the learning curve: 54 comparisons, every bootstrap p = 0
    few = c.holm_planned_and_grouped(df, _with_B(dev_cfg, 1000), by="family")
    assert np.allclose(few["p_holm"], 54 / 1000) and not few["reject"].any()  # never below alpha
    assert np.allclose(few["p_holm_d038"], 18 / 1000) and few["reject_d038"].all()
    many = c.holm_planned_and_grouped(df, _with_B(dev_cfg, 10000), by="family")
    assert np.allclose(many["p_holm"], 54 / 10000) and many["reject"].all()


def test_a_larger_family_never_gives_a_smaller_p(dev_cfg) -> None:
    rng = np.random.default_rng(0)
    df = _comparisons(6, 3).assign(p=rng.uniform(0, 0.2, 18).round(3))
    out = c.holm_planned_and_grouped(df, _with_B(dev_cfg, 1000), by="family")
    assert (out["p_holm"] >= out["p_holm_d038"] - 1e-12).all()
    assert list(out.index) == list(df.index)


def test_experiment_bootstrap_override(dev_cfg) -> None:
    base = int(dev_cfg["evaluation"]["bootstrap_B"])
    lc = c.experiment_cfg(dev_cfg, "learning-curve")
    assert int(lc["evaluation"]["bootstrap_B"]) == int(
        dev_cfg["experiments"]["bootstrap_B"]["learning-curve"]
    )
    assert c.experiment_cfg(dev_cfg, "failure-rate") is dev_cfg
    assert int(dev_cfg["evaluation"]["bootstrap_B"]) == base  # the original is unchanged
