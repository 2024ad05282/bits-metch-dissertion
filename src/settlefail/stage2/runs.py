"""Pinned Stage 2 runs (spec rule 11) and the pre-registration guard (spec rule 5).

``stage2_run(cfg, command)`` wraps Stage 1's ``RunContext`` (run folder, config copy, log and a
manifest with the git state at the start, package versions and input-file checksums) and adds:

- in full mode, a refusal when ``src/``, ``configs/``, ``tests/`` or ``pyproject.toml`` have
  uncommitted changes (``stage2.pinned_runs.require_clean_code``), so every reported result is
  pinned to a commit; generated reports and docs may be dirty (a run rewrites them);
- the check that the Stage 1 contract files still match ``stage1_inputs.json``.

``require_prereg`` refuses a label-based run before the ``stage2-prereg`` tag, or when the
pre-registered files differ from the tagged version and no logged deviation is named.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager

from settlefail.config import Config
from settlefail.stage2 import io
from settlefail.stage2.config import prereg_files, s2
from settlefail.utils.manifest import RunContext
from settlefail.utils.system import run_cmd

log = logging.getLogger(__name__)

CODE_PATHS = ("src/", "configs/", "tests/", "pyproject.toml")
PREREG_TAG = "stage2-prereg"


class UnpinnedRun(RuntimeError):
    """A full-mode run on uncommitted code."""


class PreregError(RuntimeError):
    """A label-based run before (or outside) the pre-registration."""


def code_changes(cfg: Config) -> list[str]:
    """Uncommitted changes (tracked or untracked) under the code paths."""
    out = []
    for line in io.git_porcelain(cfg):
        # "XY path"; run_cmd strips the output, so the first line may lose its leading space
        m = re.match(r"^\s*(\S{1,2})\s+(.+)$", line)
        if not m:
            continue
        path = m[2].strip().strip('"')
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        if path.startswith(CODE_PATHS):
            out.append(line.strip())
    return out


def preflight(cfg: Config, verify_contract: bool = True) -> list[str]:
    """Raise ``UnpinnedRun`` (full mode, uncommitted code) or ``ContractChanged``; returns the
    uncommitted code changes (empty in a pinned run)."""
    changes = code_changes(cfg)
    if changes and cfg.mode == "full" and s2(cfg)["pinned_runs"]["require_clean_code"]:
        raise UnpinnedRun(
            "Full-mode Stage 2 runs need committed code (spec rule 11); uncommitted: "
            + "; ".join(changes[:10])
        )
    if verify_contract:
        io.verify_stage1_inputs(cfg)
    return changes


@contextmanager
def stage2_run(cfg: Config, command: str, verify_contract: bool = True) -> Iterator[RunContext]:
    """A Stage 2 run folder with a manifest pinned to the code (see the module docstring)."""
    changes = preflight(cfg, verify_contract)
    with RunContext(cfg, command) as run:
        run.log_metrics(code_clean=not changes, scope=io.scope(cfg))
        if verify_contract:
            run.add_inputs(*io.contract_files(cfg), io.stage1_inputs_path(cfg))
        yield run


def prereg_status(cfg: Config) -> dict:
    """Whether the tag exists and the pre-registered files equal their tagged version."""
    commit = io.tag_commit(cfg, PREREG_TAG)
    if commit is None:
        return {"tag": None, "files_match": False, "changed": []}
    changed = []
    for rel in prereg_files(cfg):
        diff = run_cmd(["git", "diff", "--name-only", PREREG_TAG, "--", rel], cwd=cfg.root)
        if diff:
            changed.append(rel)
    return {"tag": commit, "files_match": not changed, "changed": changed}


def require_prereg(cfg: Config, deviation: str | None = None) -> dict:
    """Refuse a label-based run before ``stage2-prereg``; after it, a change to the
    pre-registered files needs a deviation id that is logged in ``docs/decisions.md``."""
    st = prereg_status(cfg)
    if st["tag"] is None:
        raise PreregError(
            f"No {PREREG_TAG} tag: label-based Stage 2 runs wait for the pre-registration "
            "(checkpoint 2, spec rule 5)."
        )
    if not st["files_match"]:
        log_text = (cfg.root / "docs" / "decisions.md").read_text(encoding="utf-8")
        if not deviation or f"### {deviation} " not in log_text:
            raise PreregError(
                f"Pre-registered files changed since {PREREG_TAG}: {st['changed']}. This is a "
                "deviation (checkpoint 3): log it in docs/decisions.md and pass --deviation <id>."
            )
        st["deviation"] = deviation
    return st
