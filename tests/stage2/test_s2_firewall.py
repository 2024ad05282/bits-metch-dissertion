"""Spec rule 2: the label-free modules never name a label column, and the label code lives in
separate modules."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

STAGE2 = Path(__file__).resolve().parents[2] / "src" / "settlefail" / "stage2"
LABEL_FREE = (
    "rules.py",
    "confidence.py",
    "cost.py",
    "decision.py",
    "explain.py",
    "capacity.py",
    "engine.py",
    "baselines.py",
)
LABEL_MODULES = (
    "rule_validation.py",
    "multiclass_xgb.py",
    "oracle.py",
    "simulate.py",
    "metrics.py",
    "experiments.py",
)
PATTERN = re.compile(r"\b(failed|fail_reason|scenario_mask)\b")


@pytest.mark.parametrize("name", LABEL_FREE)
def test_label_free_modules_never_name_a_label_column(name):
    text = (STAGE2 / name).read_text(encoding="utf-8")
    hits = [
        f"{i}: {line.strip()}"
        for i, line in enumerate(text.splitlines(), 1)
        if PATTERN.search(line)
    ]
    assert not hits, f"{name} names a label column: {hits}"


@pytest.mark.parametrize("name", LABEL_FREE + LABEL_MODULES)
def test_every_module_of_the_spec_exists(name):
    assert (STAGE2 / name).is_file()


def test_the_scan_catches_a_label_name():
    assert PATTERN.search('df["failed"]')
    assert PATTERN.search("x = row.fail_reason")
    assert not PATTERN.search("p_fail_final, fails prevented")


@pytest.mark.parametrize("name", LABEL_FREE)
def test_label_free_modules_never_import_label_code(name):
    text = (STAGE2 / name).read_text(encoding="utf-8")
    for mod in LABEL_MODULES:
        stem = mod.removesuffix(".py")
        assert not re.search(rf"\b(import|from)\b[^\n]*\b{stem}\b", text), f"{name} imports {stem}"
    assert "load_labels" not in text
