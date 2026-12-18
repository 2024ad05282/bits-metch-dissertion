"""Hardware and software facts, used by ``setup-check`` and by run manifests."""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import psutil

KEY_PACKAGES = [
    "numpy",
    "pandas",
    "pyarrow",
    "scipy",
    "scikit-learn",
    "xgboost",
    "optuna",
    "shap",
    "statsmodels",
    "scikit-posthocs",
    "matplotlib",
    "huggingface_hub",
    "pyyaml",
    "python-dotenv",
    "typer",
    "joblib",
    "tabpfn-client",
]


def run_cmd(args: list[str], timeout: float = 30.0, cwd: Path | None = None) -> str | None:
    """Run a command and return its stdout, or None if it fails."""
    try:
        res = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=True,
            cwd=cwd,
            encoding="utf-8",
            errors="replace",
        )
        return res.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def package_versions(names: list[str] | None = None) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in names or KEY_PACKAGES:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    return out


def cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def gpu_info() -> list[dict[str, str]]:
    out = run_cmd(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]
    )
    gpus: list[dict[str, str]] = []
    for line in (out or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            gpus.append({"name": parts[0], "memory": parts[1], "driver": parts[2]})
    return gpus


def xgboost_cuda_available() -> tuple[bool, str]:
    """Try a tiny XGBoost fit on the GPU. Returns (ok, message)."""
    try:
        import numpy as np
        import xgboost as xgb

        rng = np.random.default_rng(0)
        X = rng.normal(size=(512, 4)).astype("float32")
        y = (X[:, 0] > 0).astype("float32")
        booster = xgb.train(
            {
                "device": "cuda",
                "tree_method": "hist",
                "verbosity": 0,
                "objective": "binary:logistic",
            },
            xgb.DMatrix(X, label=y),
            3,
        )
        ok = '"device":"cuda' in booster.save_config().replace(" ", "")
        return ok, "XGBoost trained on device=cuda" if ok else "XGBoost fell back to CPU"
    except Exception as exc:  # noqa: BLE001 - any failure means "no usable GPU"
        return False, f"{type(exc).__name__}: {str(exc).splitlines()[0][:160]}"


def git_info(root: Path) -> dict[str, Any]:
    head = run_cmd(["git", "rev-parse", "HEAD"], cwd=root)
    status = run_cmd(["git", "status", "--porcelain"], cwd=root)
    return {
        "git_hash": head or "uncommitted",
        "git_dirty": bool(status) if status is not None else None,
    }


# untracked files in these folders are code or settings: their content enters code_diff_sha256
CODE_DIRS = ("src/", "configs/", "tests/")


def git_state(root: Path, max_files: int = 200) -> dict[str, Any]:
    """``git_info`` plus what differs from HEAD, so a run on uncommitted code still names its code.

    - ``git_changed_files``: the ``git status --porcelain`` lines (untracked files included),
      at most ``max_files`` of them; ``git_changed_count`` is the full count.
    - ``code_diff_sha256``: a hash of ``git diff HEAD`` (every tracked change) and of the
      untracked files under ``CODE_DIRS``. Two runs with the same HEAD and the same hash ran the
      same code; the hash is ``None`` for a clean tree.
    """
    info = git_info(root)
    status = run_cmd(["git", "status", "--porcelain", "--untracked-files=all"], cwd=root)
    lines = [line.strip() for line in (status or "").splitlines() if line.strip()]
    digest = None
    if lines:
        h = hashlib.sha256((run_cmd(["git", "diff", "HEAD"], cwd=root) or "").encode("utf-8"))
        for line in sorted(lines):
            m = re.match(r"^(\S{1,2})\s+(.+)$", line)  # "XY path" (run_cmd strips the first space)
            if not m or m[1] != "??":
                continue
            rel = m[2].strip().strip('"')
            if rel.startswith(CODE_DIRS) and (Path(root) / rel).is_file():
                h.update(rel.encode("utf-8"))
                h.update((Path(root) / rel).read_bytes())
        digest = h.hexdigest()
    return {
        **info,
        "git_changed_count": len(lines),
        "git_changed_files": lines[:max_files],
        "code_diff_sha256": digest,
    }


def system_snapshot(root: Path, check_gpu_training: bool = True) -> dict[str, Any]:
    """Collect the environment facts for reports/environment.md and run manifests."""
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(root)
    gpus = gpu_info()
    cuda_ok, cuda_msg = (
        xgboost_cuda_available()
        if (gpus and check_gpu_training)
        else (False, "no NVIDIA GPU found" if not gpus else "not checked")
    )
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "git_version": run_cmd(["git", "--version"]),
        "disk_free_gb": round(disk.free / 1e9, 1),
        "disk_total_gb": round(disk.total / 1e9, 1),
        "ram_total_gb": round(vm.total / 1e9, 1),
        "ram_available_gb": round(vm.available / 1e9, 1),
        "cpu_name": cpu_name(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "gpus": gpus,
        "xgboost_cuda": cuda_ok,
        "xgboost_cuda_message": cuda_msg,
        "packages": package_versions(),
    }


def render_environment_md(snap: dict[str, Any], python_ok: bool, disk_ok: bool) -> str:
    gpu_txt = "; ".join(f"{g['name']} ({g['memory']}, driver {g['driver']})" for g in snap["gpus"])
    rows = [
        ("Checked at", snap["timestamp"]),
        (
            "Python",
            f"{snap['python_version']} ({'OK' if python_ok else 'outside 3.10-3.12: see decisions.md D-002'})",
        ),
        ("Platform", snap["platform"]),
        ("git", snap["git_version"] or "not found"),
        (
            "Free disk",
            f"{snap['disk_free_gb']} GB of {snap['disk_total_gb']} GB ({'OK, >= 3 GB' if disk_ok else 'below 3 GB'})",
        ),
        (
            "RAM",
            f"{snap['ram_total_gb']} GB total, {snap['ram_available_gb']} GB available at check time",
        ),
        (
            "CPU",
            f"{snap['cpu_name']} - {snap['cpu_physical_cores']} physical / {snap['cpu_logical_cores']} logical cores",
        ),
        ("GPU (nvidia-smi)", gpu_txt or "none found"),
        (
            "XGBoost on GPU",
            f"{'yes' if snap['xgboost_cuda'] else 'no'} ({snap['xgboost_cuda_message']})",
        ),
    ]
    lines = [
        "# Environment",
        "",
        "Generated by `python -m settlefail.cli setup-check`. Re-run it to refresh.",
        "",
        "| Item | Value |",
        "|---|---|",
    ]
    lines += [f"| {k} | {v} |" for k, v in rows]
    lines += ["", "## Package versions", "", "| Package | Version |", "|---|---|"]
    lines += [f"| {k} | {v or 'not installed'} |" for k, v in snap["packages"].items()]
    lines += ["", "The exact dependency tree is pinned in `requirements.lock.txt`.", ""]
    return "\n".join(lines)
