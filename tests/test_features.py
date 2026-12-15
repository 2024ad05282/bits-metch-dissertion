"""Rule 1: only the 20 features can reach a model, through get_model_inputs()."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from settlefail.features.preprocess import (
    HELPER_COLUMNS,
    FeatureSpec,
    Preprocessor,
    get_model_inputs,
)


def test_returns_exactly_the_20_features(dev_cfg, make_trades) -> None:
    X = get_model_inputs(make_trades(), dev_cfg)
    assert list(X.columns) == list(FeatureSpec.from_config(dev_cfg).features)
    assert X.shape[1] == 20


def test_forbidden_and_helper_columns_never_returned(dev_cfg, make_trades) -> None:
    df = make_trades().assign(split="train", cold_start=False)
    X = get_model_inputs(df, dev_cfg)
    assert not set(X.columns) & set(dev_cfg["features"]["forbidden"])
    assert not set(X.columns) & set(HELPER_COLUMNS)


def test_default_spec_matches_config(dev_cfg, make_trades) -> None:
    df = make_trades()
    assert list(get_model_inputs(df).columns) == list(get_model_inputs(df, dev_cfg).columns)


@pytest.mark.parametrize(
    "bad",
    [
        "failed",
        "fail_reason",
        "scenario_mask",
        "notional",
        "cpty_id",
        "trade_date",
        "settle_date",
        "month_idx",
        "settlement_lag_bd",
    ],
)
def test_tampered_feature_list_is_refused(dev_cfg, make_trades, bad) -> None:
    data = dev_cfg.to_dict()
    data["features"]["numeric"] = [*data["features"]["numeric"][:-1], bad]
    with pytest.raises(ValueError):
        get_model_inputs(make_trades(), data)


def test_missing_feature_raises(dev_cfg, make_trades) -> None:
    with pytest.raises(KeyError):
        get_model_inputs(make_trades().drop(columns=["ssi_age_days"]), dev_cfg)


def test_preprocessor_columns_derive_only_from_features(dev_cfg, make_trades) -> None:
    spec = FeatureSpec.from_config(dev_cfg)
    X = get_model_inputs(make_trades(), dev_cfg)
    pre = Preprocessor(spec).fit(X)
    forbidden = set(dev_cfg["features"]["forbidden"]) | set(HELPER_COLUMNS)
    for kind in ("xgb", "lr"):
        names, src = pre.feature_names(kind), pre.source_features(kind)
        assert len(names) == len(src) == pre.transform(X, kind).shape[1]
        assert set(src) <= set(spec.features)
        assert not any(n.split("=")[0].split("__")[0] in forbidden for n in names)


def test_preprocessor_refuses_raw_frames(dev_cfg, make_trades) -> None:
    pre = Preprocessor(FeatureSpec.from_config(dev_cfg))
    with pytest.raises(ValueError):
        pre.fit(make_trades())  # all 30+ columns, not get_model_inputs output


def test_lr_matrix_is_imputed_and_xgb_keeps_nan(dev_cfg, make_trades) -> None:
    X = get_model_inputs(make_trades(), dev_cfg)
    pre = Preprocessor(FeatureSpec.from_config(dev_cfg)).fit(X)
    assert np.isnan(pre.transform(X, "xgb")).any()
    lr = pre.transform(X, "lr")
    assert not np.isnan(lr).any()
    n_num = len(pre.spec.numeric)
    assert np.allclose(lr[:, :n_num].mean(axis=0), 0, atol=0.2)  # scaled around 0


def test_unknown_category_maps_to_all_zero(dev_cfg, make_trades) -> None:
    train = get_model_inputs(make_trades(seed=1), dev_cfg)
    train["asset_class"] = pd.Categorical(["equity"] * len(train), categories=["equity", "repo"])
    pre = Preprocessor(FeatureSpec.from_config(dev_cfg)).fit(train)
    test = get_model_inputs(make_trades(n=10, seed=2), dev_cfg)
    test["asset_class"] = pd.Categorical(["repo"] * 10, categories=["equity", "repo"])
    out = pre.transform(test, "xgb")
    cols = [i for i, n in enumerate(pre.feature_names("xgb")) if n.startswith("asset_class=")]
    assert pre.categories_["asset_class"] == ["equity"]
    assert out[:, cols].sum() == 0
