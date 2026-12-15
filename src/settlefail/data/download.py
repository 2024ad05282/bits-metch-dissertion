"""Phase 1, layer 1: download the dataset snapshot from Hugging Face.

Nothing under ``truth/`` is ever fetched: the ignore patterns exclude it, the file list is
checked before downloading, and the folder is checked again afterwards. Files in ``data/raw/``
are never modified after download. ``data/raw/MANIFEST.json`` records the dataset commit SHA and
a SHA-256 hash per file; the revision is then pinned in ``configs/base.yaml``.
"""

from __future__ import annotations

import fnmatch
import logging
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from settlefail.config import Config
from settlefail.utils.io import sha256_file, write_json

log = logging.getLogger(__name__)
FORBIDDEN_PREFIX = "truth/"


def _token(cfg: Config) -> bool | None:
    """``False`` = anonymous (public dataset; never send a stored token), ``None`` = default."""
    return False if cfg.get_in("data.hf_anonymous", True) else None


def _selected(name: str, allow: list[str], ignore: list[str]) -> bool:
    if any(fnmatch.fnmatch(name, pat) for pat in ignore):
        return False
    return any(fnmatch.fnmatch(name, pat) for pat in allow)


def repo_layout(cfg: Config) -> dict[str, Any]:
    """List the repository files (names and sizes) without downloading anything.

    Files under ``truth/`` are only counted, never named or fetched.
    """
    from huggingface_hub import HfApi

    token = _token(cfg)
    api = HfApi(token=token)
    info = api.dataset_info(
        cfg["data"]["hf_repo"],
        revision=cfg["data"]["hf_revision"],
        files_metadata=True,
        token=token,
    )
    allow, ignore = cfg["data"]["allow_patterns"], cfg["data"]["ignore_patterns"]
    files, truth_count = [], 0
    for sib in info.siblings:
        if sib.rfilename.startswith(FORBIDDEN_PREFIX):
            truth_count += 1
            continue
        files.append(
            {
                "path": sib.rfilename,
                "bytes": sib.size or 0,
                "selected": _selected(sib.rfilename, allow, ignore),
            }
        )
    return {
        "sha": info.sha,
        "last_modified": str(info.last_modified),
        "gated": info.gated,
        "private": info.private,
        "files": files,
        "truth_files_in_repo": truth_count,
    }


def pin_revision(config_file: Path, sha: str) -> bool:
    """Write the dataset commit SHA into ``data.hf_revision`` of ``config_file`` (keeps comments)."""
    text = config_file.read_text(encoding="utf-8")
    pattern = re.compile(r"^(\s*hf_revision:\s*)(\S+)(.*)$", re.MULTILINE)
    match = pattern.search(text)
    if match is None:
        raise ValueError(f"No hf_revision key found in {config_file}")
    if match.group(2) == sha:
        return False
    new = pattern.sub(lambda m: f"{m.group(1)}{sha}{m.group(3)}", text, count=1)
    config_file.write_text(new, encoding="utf-8")
    return True


def download(cfg: Config) -> Path:
    """Download the allowed files into ``data/raw/`` and write ``MANIFEST.json``."""
    from huggingface_hub import snapshot_download

    layout = repo_layout(cfg)
    if layout["gated"] or layout["private"]:
        raise RuntimeError(
            "The dataset is gated or private. Please log in yourself with "
            "`hf auth login`, then set data.hf_anonymous: false in the config."
        )
    selected = [f for f in layout["files"] if f["selected"]]
    if any(f["path"].startswith(FORBIDDEN_PREFIX) for f in selected):
        raise RuntimeError("Refusing to download: a selected file is under truth/.")
    total_mb = sum(f["bytes"] for f in selected) / 1e6
    log.info(
        "Dataset %s @ %s: %d files selected (%.1f MB); %d truth/ files are NOT downloaded",
        cfg["data"]["hf_repo"],
        layout["sha"][:12],
        len(selected),
        total_mb,
        layout["truth_files_in_repo"],
    )
    if total_mb > 2000:
        raise RuntimeError(f"Download of {total_mb:.0f} MB exceeds ~2 GB: ask the student first.")

    raw = cfg.raw_dir
    raw.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=cfg["data"]["hf_repo"],
        repo_type="dataset",
        revision=layout["sha"],
        allow_patterns=cfg["data"]["allow_patterns"],
        ignore_patterns=cfg["data"]["ignore_patterns"],
        local_dir=raw,
        token=_token(cfg),
    )
    if (raw / "truth").exists():
        raise RuntimeError("truth/ appeared in data/raw: delete it and check the ignore patterns.")

    files = sorted(
        p
        for p in raw.rglob("*")
        if p.is_file() and ".cache" not in p.parts and p.name != "MANIFEST.json"
    )
    manifest = {
        "repo": cfg["data"]["hf_repo"],
        "revision": layout["sha"],
        "repo_last_modified": layout["last_modified"],
        "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "allow_patterns": cfg["data"]["allow_patterns"],
        "ignore_patterns": cfg["data"]["ignore_patterns"],
        "truth_files_in_repo_not_downloaded": layout["truth_files_in_repo"],
        "files": {
            p.relative_to(raw).as_posix(): {"sha256": sha256_file(p), "bytes": p.stat().st_size}
            for p in files
        },
    }
    out = write_json(manifest, raw / "MANIFEST.json")
    log.info("Wrote %s (%d files)", out.relative_to(cfg.root).as_posix(), len(files))

    base = cfg.root / "configs" / "base.yaml"
    if pin_revision(base, layout["sha"]):
        log.info("Pinned data.hf_revision = %s in configs/base.yaml", layout["sha"])
    return out
