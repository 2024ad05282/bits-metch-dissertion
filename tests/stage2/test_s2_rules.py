"""Stage 2 Phase 2: the evidence-rule language (no eval, validated columns and values)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from settlefail.stage2 import rules as R
from settlefail.stage2.config import load_stage2_config


@pytest.fixture(scope="module")
def cfg2():
    return load_stage2_config("configs/dev.yaml")


@pytest.fixture
def frame():
    return pd.DataFrame(
        {
            "ssi_match_status": pd.Categorical(
                ["matched", "mismatch", "missing", None, "matched"],
                categories=["matched", "mismatch", "missing"],
            ),
            "hours_to_confirmation": [1.0, 30.0, np.nan, 24.0, 25.0],
            "amendment_count": [0, 2, 3, 1, 0],
            "is_cross_border": np.array([1, 1, 0, 1, 0], dtype=np.int8),
            "holiday_in_settlement_window": np.array([1, 0, 0, 1, 1], dtype=np.int8),
            "market_volatility_level": [10.0, 20.0, 30.0, 40.0, 50.0],
        }
    )


def _rule(cfg, raw):
    return R.parse_rule({"id": "T", "cause": "unmatched", **raw}, cfg)


@pytest.mark.parametrize(
    "clause, expected",
    [
        ({"col": "hours_to_confirmation", "op": ">", "value": 24}, [0, 1, 0, 0, 1]),
        ({"col": "hours_to_confirmation", "op": ">=", "value": 24}, [0, 1, 0, 1, 1]),
        ({"col": "hours_to_confirmation", "op": "<", "value": 24}, [1, 0, 0, 0, 0]),
        ({"col": "hours_to_confirmation", "op": "<=", "value": 24}, [1, 0, 0, 1, 0]),
        ({"col": "hours_to_confirmation", "op": "==", "value": 24}, [0, 0, 0, 1, 0]),
        ({"col": "hours_to_confirmation", "op": "!=", "value": 24}, [1, 1, 0, 0, 1]),  # null: false
        ({"col": "hours_to_confirmation", "op": "isnull"}, [0, 0, 1, 0, 0]),
        ({"col": "hours_to_confirmation", "op": "notnull"}, [1, 1, 0, 1, 1]),
        (
            {"col": "ssi_match_status", "op": "in", "value": ["mismatch", "missing"]},
            [0, 1, 1, 0, 0],
        ),
        ({"col": "ssi_match_status", "op": "not_in", "value": ["matched"]}, [0, 1, 1, 0, 0]),
        ({"col": "ssi_match_status", "op": "==", "value": "matched"}, [1, 0, 0, 0, 1]),
        ({"col": "ssi_match_status", "op": "!=", "value": "matched"}, [0, 1, 1, 0, 0]),
        ({"col": "amendment_count", "op": "in", "value": [2, 3]}, [0, 1, 1, 0, 0]),
    ],
)
def test_every_operator_and_nulls(cfg2, frame, clause, expected):
    rule = _rule(cfg2, {"all": [clause]})
    assert R.rule_mask(frame, rule).astype(int).tolist() == expected


def test_all_and_any(cfg2, frame):
    clauses = [
        {"col": "holiday_in_settlement_window", "op": "==", "value": 1},
        {"col": "is_cross_border", "op": "==", "value": 1},
    ]
    assert R.rule_mask(frame, _rule(cfg2, {"all": clauses})).astype(int).tolist() == [1, 0, 0, 1, 0]
    assert R.rule_mask(frame, _rule(cfg2, {"any": clauses})).astype(int).tolist() == [1, 1, 0, 1, 1]


def test_quantile_is_resolved_on_train_only(cfg2, frame):
    rule = _rule(
        cfg2, {"all": [{"col": "market_volatility_level", "op": ">", "value": {"quantile": 0.5}}]}
    )
    with pytest.raises(R.RuleError, match="resolve"):
        R.rule_mask(frame, rule)
    train = pd.DataFrame({"market_volatility_level": [0.0, 10.0, 20.0, np.nan]})
    (resolved,), thr = R.resolve([rule], train)
    assert thr == {"market_volatility_level@0.5": 10.0}  # nulls ignored
    assert R.rule_mask(frame, resolved).astype(int).tolist() == [0, 1, 1, 1, 1]


@pytest.mark.parametrize(
    "clause, msg",
    [
        ({"col": "notional", "op": ">", "value": 1}, "20 model features"),
        ({"col": "failed", "op": "==", "value": 1}, "20 model features"),
        ({"col": "ssi_age_days", "op": "~", "value": 1}, "not allowed"),
        ({"col": "ssi_match_status", "op": "in", "value": ["bad_level"]}, "unknown levels"),
        ({"col": "instruction_hour_bucket", "op": "in", "value": ["evening"]}, "unknown levels"),
        ({"col": "ssi_match_status", "op": ">", "value": "matched"}, "categorical"),
        ({"col": "is_cross_border", "op": "==", "value": 2}, "binary"),
        ({"col": "ssi_age_days", "op": "isnull", "value": 3}, "no value"),
        ({"col": "ssi_age_days", "op": ">", "value": "365"}, "number"),
        ({"col": "is_cross_border", "op": ">", "value": {"quantile": 0.5}}, "quantile"),
        ({"col": "ssi_age_days", "op": ">", "value": {"quantile": 1.5}}, "quantile"),
    ],
)
def test_invalid_clauses_are_refused(cfg2, clause, msg):
    with pytest.raises(R.RuleError, match=msg):
        _rule(cfg2, {"all": [clause]})


def test_rule_needs_one_mode_and_a_known_cause(cfg2):
    c = [{"col": "ssi_age_days", "op": ">", "value": 1}]
    with pytest.raises(R.RuleError, match="exactly one"):
        R.parse_rule({"id": "X", "cause": "unmatched", "all": c, "any": c}, cfg2)
    with pytest.raises(R.RuleError, match="cause"):
        R.parse_rule({"id": "X", "cause": "weather", "all": c}, cfg2)
    with pytest.raises(R.RuleError, match="clause keys"):
        R.parse_rule({"id": "X", "cause": "unmatched", "all": [{**c[0], "eval": "x"}]}, cfg2)


def test_the_pre_registered_files_parse(cfg2):
    ev = R.evidence_rules(cfg2)
    assert len(ev) == 12 and len({r.id for r in ev}) == 12
    assert "UNM_NO_CONFIRM" not in {r.id for r in ev}  # removed at checkpoint 2 (D-057)
    assert {r.cause for r in ev} == set(cfg2["targets"]["reason_classes"])
    keep = R.keep_criteria(cfg2)
    assert keep == {"min_fired_fails": 300, "min_precision_lower": 0.5, "min_lift_lower": 1.5}
    st = R.static_rules(cfg2)
    assert [r.priority for r in st] == [1, 2, 3, 4]
    assert [r.action for r in st] == ["fix_ssi", "arrange_borrow", "chase_confirmation", "escalate"]


def test_data_check_reports_missing_levels(cfg2, frame):
    rule = _rule(cfg2, {"all": [{"col": "ssi_match_status", "op": "in", "value": ["missing"]}]})
    chk = R.data_check([rule], frame.iloc[[0, 1]], cfg2)  # no "missing" in these rows
    assert chk.loc[0, "values_missing_in_train"] == "ssi_match_status=missing"
    assert chk.loc[0, "train_trades_fired"] == 0
