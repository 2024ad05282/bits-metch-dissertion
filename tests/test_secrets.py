"""Secrets never reach git: no Prior Labs token in any tracked file, and .env stays ignored.

The test never opens ``.env``: it only scans files that git tracks or would add.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

# Built by concatenation so that this file does not contain the pattern itself. A real token is
# the prefix followed by a long random string; mentions of the bare prefix in docs are allowed.
TOKEN_PATTERN = re.compile("tabpfn" + "_sk_" + r"[A-Za-z0-9_\-]{8,}")
BINARY_SUFFIXES = {".png", ".svg", ".pdf", ".parquet", ".pkl", ".joblib", ".ubj", ".zip"}


def _git(root: Path, *args: str) -> list[str]:
    try:
        out = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git not available")
    return [line for line in out.stdout.splitlines() if line.strip()]


def _candidate_files(root: Path) -> list[Path]:
    tracked = _git(root, "ls-files")
    untracked = _git(root, "ls-files", "--others", "--exclude-standard")
    files = []
    for rel in sorted(set(tracked) | set(untracked)):
        path = root / rel
        if path.name == ".env" or path.suffix.lower() in BINARY_SUFFIXES or not path.is_file():
            continue
        files.append(path)
    return files


def test_no_token_in_tracked_files(root: Path) -> None:
    offenders = []
    for path in _candidate_files(root):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if TOKEN_PATTERN.search(text):
            offenders.append(path.relative_to(root).as_posix())
    assert not offenders, f"Possible API token found in: {offenders}"


def test_pattern_catches_a_fake_token() -> None:
    fake = "tabpfn" + "_sk_" + "abcdEFGH1234"
    assert TOKEN_PATTERN.search(f"TOKEN={fake}")
    assert not TOKEN_PATTERN.search("a string starting with `" + "tabpfn" + "_sk_`")


def test_env_file_is_ignored_and_untracked(root: Path) -> None:
    res = subprocess.run(["git", "check-ignore", "-q", ".env"], cwd=root)
    assert res.returncode == 0, ".env must be listed in .gitignore"
    assert _git(root, "ls-files", ".env") == [], ".env must never be tracked"
    assert (root / ".env.example").exists()
