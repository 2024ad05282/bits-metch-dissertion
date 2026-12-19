"""The mid-term report builder: abstract length, links, the student to-do scan (Phase M5)."""

from __future__ import annotations

from types import SimpleNamespace

from settlefail.stage2 import midterm

FACTS = {
    "total_rows": 3144572,
    "test_rows": 551978,
    "xgb_pr_auc": 0.3449,
    "no_skill_pr_auc": 0.0447,
    "tabpfn_diff": 0.0038,
    "tabpfn_lo": 0.0011,
    "tabpfn_hi": 0.0063,
    "tabpfn_p_holm": 0.036,
    "lc_small_size": 1000,
    "lc_small_diff": 0.0558,
    "lc_large_size": 2043690,
    "lc_large_diff": 0.0038,
    "reason_macro_f1": 0.6813,
    "rules_kept": 4,
    "rules_total": 12,
    "days": 24,
    "budget": 0.02,
    "engine_pa": 12345.6,
    "risk_only_pa": 10000.0,
    "diff": 2345.6,
    "diff_lo": -100.0,
    "diff_hi": 4000.0,
    "days_better": 20,
    "engine_fp": 8.06,
    "risk_only_fp": 19.05,
    "el_pa_diff": 2382.0,
    "el_pa_lo": -703.0,
    "el_pa_hi": 6171.0,
    "el_ns_diff": 12271.0,
    "el_ns_lo": 8119.0,
    "el_ns_hi": 16700.0,
}


def test_abstract_is_short_and_uses_the_facts():
    text = midterm.abstract_text(FACTS)
    assert midterm.word_count(text) <= midterm.ABSTRACT_MAX_WORDS
    for needle in ("3,144,572", "551,978", "0.345", "+0.0038", "+0.0558", "0.681", "4 of 12",
                   "24 settlement days", "2%", "+€2,346", "−€100", "20 of 24 days",
                   "8.06 vs 19.05", "+€12,271 [+€8,119, +€16,700]"):
        assert needle in text, needle
    # the CI of +2,346 includes 0: no "more penalty" claim; fewer fails is stated
    assert "about the same penalty" in text and "fewer fails" in text
    assert "cost awareness" in text
    assert "simulated expected values" in text and "preliminary" in text


def test_links_are_relative_to_the_report(tmp_path):
    cfg = SimpleNamespace(root=tmp_path, reports_dir=tmp_path / "reports" / "dev")
    fig = tmp_path / "reports" / "figures" / "a.png"
    assert midterm.rel(cfg, fig) == "../figures/a.png"
    cfg_full = SimpleNamespace(root=tmp_path, reports_dir=tmp_path / "reports")
    assert midterm.rel(cfg_full, fig) == "figures/a.png"
    assert midterm.source(cfg_full, fig) == "<!-- source: reports/figures/a.png -->"


def test_student_todo_scans_and_deduplicates(tmp_path):
    rep = tmp_path / "reports"
    rep.mkdir()
    (tmp_path / "docs").mkdir()
    (rep / "06_x.md").write_text(
        "| a | [STUDENT: fill the licence row] | [STUDENT] |\n## 10. Realism (template for the "
        "student)\n",
        encoding="utf-8",
    )
    (rep / "stage1_summary.md").write_text("| b | [STUDENT: fill the licence row] |\n",
                                           encoding="utf-8")  # fmt: skip
    (tmp_path / "docs" / "stage2_assumptions.md").write_text(
        "Rates. **[STUDENT] check EUR-Lex before the write-up** and more. Next.\n",
        encoding="utf-8",
    )
    todo = midterm.student_todo(SimpleNamespace(root=tmp_path))
    scanned = todo[todo["where"].str.contains(":")]
    items = dict(zip(scanned["item"], scanned["where"], strict=True))
    assert items["[STUDENT: fill the licence row]"] == (
        "reports/06_x.md:1, reports/stage1_summary.md:1"
    )
    assert "10. Realism (template for the student)" in items
    assert "[STUDENT] check EUR-Lex before the write-up and more." in items
    assert "[STUDENT]" not in items  # a bare mark next to a longer one is not listed again
    assert (todo["where"] == "this report").sum() >= 4


def test_word_count():
    assert midterm.word_count("one  two\nthree (four)") == 4
