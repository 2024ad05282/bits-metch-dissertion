"""Phase 11: the `all` command runs every step in order and refuses after the test run."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

import settlefail.cli as cli
import settlefail.evaluation.phase9 as p9


@pytest.fixture
def calls(monkeypatch, tmp_path) -> list[str]:
    seen: list[str] = []
    for name in cli.ALL_STEPS:
        monkeypatch.setitem(
            vars(cli), name.replace("-", "_"), lambda config, n=name: seen.append(n)
        )
    monkeypatch.setattr(p9, "lock_path", lambda cfg: tmp_path / "TEST_EVALUATED.lock")
    return seen


def _run(*args: str):
    return CliRunner().invoke(cli.app, ["all", "--config", "configs/dev.yaml", *args])


def test_all_runs_every_step_in_order(calls) -> None:
    res = _run()
    assert res.exit_code == 0, res.output
    assert calls == list(cli.ALL_STEPS)
    assert "evaluate" in calls and calls.index("route") < calls.index("evaluate")


def test_all_can_resume_from_a_step(calls) -> None:
    assert _run("--from", "route").exit_code == 0
    assert calls == ["route", "evaluate", "export-stage2", "report"]
    assert _run("--from", "nonsense").exit_code == 2


def test_all_refuses_after_the_one_time_test_run(calls, tmp_path) -> None:
    (tmp_path / "TEST_EVALUATED.lock").write_text("{}", encoding="utf-8")
    assert _run().exit_code == 4 and calls == []
