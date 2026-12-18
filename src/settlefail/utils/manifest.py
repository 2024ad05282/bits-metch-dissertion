"""Run folders: ``<outputs>/runs/<timestamp>_<command>/`` with the resolved config, metrics,
log and a manifest (git hash, package versions, dataset revision, seeds, data file hashes).

The git fields describe the code the run **started** with (``git_recorded_at: "start"``): HEAD,
whether the tree was dirty, the changed files and ``code_diff_sha256`` (a hash of the uncommitted
changes), so a run on uncommitted code can still be matched to its code. ``git_at_end`` repeats
HEAD and the dirty flag when the run finished (a run that rewrites tracked reports ends dirty).
Manifests written before 2026-12-18 have no ``git_recorded_at``: their git fields were read at
the end of the run (D-040)."""

from __future__ import annotations

import logging
import time
from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import Any

import yaml

from settlefail.config import Config
from settlefail.utils.io import ensure_dir, sha256_file, write_json
from settlefail.utils.logging import add_file_handler, remove_handler
from settlefail.utils.system import git_info, git_state, package_versions

log = logging.getLogger(__name__)


def file_fingerprint(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False}
    return {"sha256": sha256_file(path), "bytes": path.stat().st_size}


class RunContext:
    """Context manager wrapping one CLI run.

    Example::

        with RunContext(cfg, "build-data") as run:
            run.add_inputs(path)
            run.log_metrics(rows=123)
    """

    def __init__(self, cfg: Config, command: str):
        self.cfg = cfg
        self.command = command
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.dir = cfg.outputs_dir / "runs" / f"{stamp}_{command}"
        self.metrics: dict[str, Any] = {}
        self.inputs: list[Path] = []
        self.outputs: list[Path] = []
        self._handler: logging.Handler | None = None
        self._t0 = 0.0
        self._git_start: dict[str, Any] = {}

    def __enter__(self) -> RunContext:
        self._git_start = git_state(self.cfg.root)  # before the run writes anything
        ensure_dir(self.dir)
        with (self.dir / "config.yaml").open("w", encoding="utf-8") as fh:
            yaml.safe_dump(self.cfg.to_dict(), fh, sort_keys=False, allow_unicode=True)
        self._handler = add_file_handler(self.dir / "run.log")
        self._t0 = time.perf_counter()
        log.info("Run '%s' (mode=%s) -> %s", self.command, self.cfg.mode, self._rel(self.dir))
        return self

    def _rel(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.cfg.root).as_posix()
        except ValueError:
            return str(path)

    def add_inputs(self, *paths: Path) -> None:
        self.inputs.extend(Path(p) for p in paths)

    def add_outputs(self, *paths: Path) -> None:
        self.outputs.extend(Path(p) for p in paths)

    def log_metrics(self, **values: Any) -> None:
        self.metrics.update(values)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        duration = time.perf_counter() - self._t0
        status = "ok" if exc_type is None else f"failed: {exc_type.__name__}: {exc}"
        write_json(self.metrics, self.dir / "metrics.json")
        manifest = {
            "command": self.command,
            "mode": self.cfg.mode,
            "status": status,
            "duration_s": round(duration, 2),
            "config_source": self._rel(self.cfg.source) if self.cfg.source else None,
            "config_hash": self.cfg.hash(),
            **self._git_start,
            "git_recorded_at": "start",
            "git_at_end": git_info(self.cfg.root),
            "dataset_repo": self.cfg.get_in("data.hf_repo"),
            "dataset_revision": self.cfg.get_in("data.hf_revision"),
            "seeds": {
                "project": self.cfg.seed,
                "experiments": self.cfg.get_in("experiments.seeds"),
            },
            "packages": package_versions(),
            "input_files": {self._rel(p): file_fingerprint(p) for p in self.inputs},
            "output_files": [self._rel(p) for p in self.outputs],
        }
        write_json(manifest, self.dir / "manifest.json")
        log.info("Run '%s' finished in %.1f s (%s)", self.command, duration, status)
        if self._handler is not None:
            remove_handler(self._handler)
