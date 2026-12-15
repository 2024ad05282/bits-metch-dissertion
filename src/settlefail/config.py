"""Configuration loading.

Configs are YAML files. A config may name a parent with ``inherits: <file>``; the child is
deep-merged over the parent. ``configs/dev.yaml`` and ``configs/full.yaml`` inherit from
``configs/base.yaml``. Paths in the config are relative to the project root.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = "configs/dev.yaml"
MODES = ("dev", "full")
N_FEATURES = 20


def project_root() -> Path:
    """Return the project root: the nearest parent folder holding pyproject.toml and configs/."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists() and (parent / "configs").is_dir():
            return parent
    return Path.cwd()


def deep_merge(base: dict, override: dict) -> dict:
    """Return a copy of ``base`` with ``override`` merged in recursively (override wins)."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _load_yaml_with_inheritance(path: Path, seen: tuple[Path, ...] = ()) -> dict:
    path = path.resolve()
    if path in seen:
        raise ValueError(f"Circular config inheritance at {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    parent = data.pop("inherits", None)
    if parent:
        base = _load_yaml_with_inheritance(path.parent / parent, (*seen, path))
        data = deep_merge(base, data)
    return data


def _validate(data: dict) -> None:
    """Fail early on a config that would break the non-negotiable rules."""
    mode = data.get("project", {}).get("mode")
    if mode not in MODES:
        raise ValueError(f"project.mode must be one of {MODES}, got {mode!r}")
    feats = data["features"]
    features = [*feats["categorical"], *feats["binary"], *feats["numeric"]]
    if len(features) != N_FEATURES or len(set(features)) != N_FEATURES:
        raise ValueError(f"Expected {N_FEATURES} distinct model features, got {len(set(features))}")
    clash = set(features) & set(feats["forbidden"])
    if clash:
        raise ValueError(f"Forbidden columns listed as model features: {sorted(clash)}")


class Config(dict):
    """A resolved configuration: a nested dict plus path helpers."""

    def __init__(self, data: dict, source: Path | None = None, root: Path | None = None):
        super().__init__(data)
        self.source = source
        self.root = root or project_root()

    # -- simple accessors -------------------------------------------------------------
    @property
    def mode(self) -> str:
        return str(self["project"]["mode"])

    @property
    def seed(self) -> int:
        return int(self["project"]["seed"])

    def get_in(self, dotted: str, default: Any = None) -> Any:
        """Read a nested value with a dotted key, e.g. ``cfg.get_in("xgb.optuna_trials")``."""
        node: Any = self
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    # -- paths ------------------------------------------------------------------------
    def path(self, key: str) -> Path:
        """Absolute path for ``paths.<key>``."""
        return (self.root / self["paths"][key]).resolve()

    @property
    def raw_dir(self) -> Path:
        return self.path("raw")

    @property
    def interim_dir(self) -> Path:
        return self.path("interim")

    @property
    def processed_dir(self) -> Path:
        return self.path("processed") / self.mode

    @property
    def outputs_dir(self) -> Path:
        return self.path("outputs")

    @property
    def models_dir(self) -> Path:
        return self.outputs_dir / "models"

    @property
    def scores_dir(self) -> Path:
        return self.outputs_dir / "scores"

    @property
    def reports_dir(self) -> Path:
        return self.path("reports")

    @property
    def tables_dir(self) -> Path:
        return self.reports_dir / "tables"

    @property
    def figures_dir(self) -> Path:
        return self.reports_dir / "figures"

    # -- serialisation ----------------------------------------------------------------
    def to_dict(self) -> dict:
        return copy.deepcopy(dict(self))

    def hash(self) -> str:
        """Short, stable hash of the resolved config (used in manifests and locks)."""
        blob = json.dumps(self.to_dict(), sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]


def resolve_config_path(path: str | Path | None) -> Path:
    """Resolve a config path given on the command line (relative to cwd, else the root)."""
    root = project_root()
    p = Path(path) if path else root / DEFAULT_CONFIG
    if not p.is_absolute():
        p = (Path.cwd() / p) if (Path.cwd() / p).exists() else (root / p)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    return p.resolve()


def load_config(path: str | Path | None = None) -> Config:
    """Load, merge and validate a config file."""
    p = resolve_config_path(path)
    data = _load_yaml_with_inheritance(p)
    _validate(data)
    return Config(data, source=p, root=project_root())
