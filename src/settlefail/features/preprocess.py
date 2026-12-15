"""Model inputs and the fitted preprocessor.

``get_model_inputs()`` is the single source of truth for what reaches a model: exactly the 20
features listed in the config. It refuses any config that lists a forbidden or helper column.

``Preprocessor`` is fitted on train rows only (rule 3) and produces two matrices:

- ``kind="xgb"``: numeric and binary features with NaN kept (XGBoost handles missing values
  natively) plus one-hot categoricals; no scaling.
- ``kind="lr"``: median imputation, a missing-indicator column for every feature that had nulls
  in train, standard scaling of numeric features, and one-hot categoricals.

Unknown category levels (not seen in train) map to all-zero one-hot rows (handle_unknown="ignore").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

import numpy as np
import pandas as pd

from settlefail.config import N_FEATURES, Config, load_config

HELPER_COLUMNS = ("month_idx", "settlement_lag_bd", "split", "cold_start")
MISSING_LEVEL = "__missing__"
Kind = Literal["xgb", "lr"]


@dataclass(frozen=True)
class FeatureSpec:
    categorical: tuple[str, ...]
    binary: tuple[str, ...]
    numeric: tuple[str, ...]
    forbidden: tuple[str, ...]

    @classmethod
    def from_config(cls, cfg: Config | dict) -> FeatureSpec:
        f = cfg["features"]
        return cls(
            tuple(f["categorical"]), tuple(f["binary"]), tuple(f["numeric"]), tuple(f["forbidden"])
        )

    @property
    def features(self) -> tuple[str, ...]:
        return (*self.categorical, *self.binary, *self.numeric)

    def check(self) -> None:
        """Raise if the spec could let a forbidden column reach a model."""
        feats = self.features
        if len(feats) != N_FEATURES or len(set(feats)) != N_FEATURES:
            raise ValueError(f"Expected {N_FEATURES} distinct features, got {len(set(feats))}")
        bad = set(feats) & (set(self.forbidden) | set(HELPER_COLUMNS))
        if bad:
            raise ValueError(f"Forbidden columns cannot be model inputs: {sorted(bad)}")


@lru_cache(maxsize=1)
def default_spec() -> FeatureSpec:
    return FeatureSpec.from_config(load_config())


def get_model_inputs(df: pd.DataFrame, cfg: Config | dict | None = None) -> pd.DataFrame:
    """Return exactly the 20 model features of ``df``, in a fixed order.

    This is the only function through which data reaches a model.
    """
    spec = FeatureSpec.from_config(cfg) if cfg is not None else default_spec()
    spec.check()
    missing = [c for c in spec.features if c not in df.columns]
    if missing:
        raise KeyError(f"Missing model features: {missing}")
    return df.loc[:, list(spec.features)].copy()


@dataclass
class Preprocessor:
    """Fitted on train only. See the module docstring."""

    spec: FeatureSpec
    categories_: dict[str, list[str]] = field(default_factory=dict)
    medians_: dict[str, float] = field(default_factory=dict)
    indicators_: list[str] = field(default_factory=list)
    means_: dict[str, float] = field(default_factory=dict)
    stds_: dict[str, float] = field(default_factory=dict)
    n_fit_rows_: int = 0

    # ---------------------------------------------------------------------------------
    def _check_columns(self, X: pd.DataFrame) -> None:
        if list(X.columns) != list(self.spec.features):
            raise ValueError(
                "Preprocessor input must be get_model_inputs(df) (the 20 features in order)"
            )

    def fit(self, X: pd.DataFrame) -> Preprocessor:
        self.spec.check()
        self._check_columns(X)
        for c in self.spec.categorical:
            s = X[c]
            counts = s.value_counts(dropna=False)
            order = (
                list(s.cat.categories)
                if isinstance(s.dtype, pd.CategoricalDtype)
                else sorted(str(v) for v in counts.index if pd.notna(v))
            )
            levels = [str(v) for v in order if counts.get(v, 0) > 0]
            if s.isna().any():
                levels.append(MISSING_LEVEL)
            self.categories_[c] = levels
        for c in (*self.spec.numeric, *self.spec.binary):
            values = X[c].to_numpy(dtype="float64", na_value=np.nan)
            self.medians_[c] = float(np.nanmedian(values))
            if np.isnan(values).any():
                self.indicators_.append(c)
            if c in self.spec.numeric:
                filled = np.where(np.isnan(values), self.medians_[c], values)
                std = float(filled.std())
                self.means_[c] = float(filled.mean())
                self.stds_[c] = std if std > 0 else 1.0
        self.n_fit_rows_ = len(X)
        return self

    # ---------------------------------------------------------------------------------
    def feature_names(self, kind: Kind) -> list[str]:
        names = [*self.spec.numeric, *self.spec.binary]
        if kind == "lr":
            names += [f"{c}__missing" for c in self.indicators_]
        for c in self.spec.categorical:
            names += [f"{c}={lvl}" for lvl in self.categories_[c]]
        return names

    def source_features(self, kind: Kind) -> list[str]:
        """Original feature name for every output column (used to aggregate SHAP values)."""
        out = [*self.spec.numeric, *self.spec.binary]
        if kind == "lr":
            out += list(self.indicators_)
        for c in self.spec.categorical:
            out += [c] * len(self.categories_[c])
        return out

    def _onehot(self, s: pd.Series, levels: list[str]) -> np.ndarray:
        values = s.astype(object)
        if MISSING_LEVEL in levels:
            values = values.where(values.notna(), MISSING_LEVEL)
        codes = pd.Categorical(values, categories=levels).codes
        out = np.zeros((len(s), len(levels)), dtype=np.float32)
        rows = np.flatnonzero(codes >= 0)
        out[rows, codes[rows]] = 1.0
        return out

    def transform(self, X: pd.DataFrame, kind: Kind = "xgb") -> np.ndarray:
        if not self.categories_:
            raise RuntimeError("Preprocessor is not fitted")
        self._check_columns(X)
        blocks = []
        # copy=True: pandas 3 (copy-on-write) can hand back read-only views
        num = X[list(self.spec.numeric)].to_numpy(dtype=np.float32, na_value=np.nan, copy=True)
        binary = X[list(self.spec.binary)].to_numpy(dtype=np.float32, na_value=np.nan, copy=True)
        if kind == "lr":
            for j, c in enumerate(self.spec.numeric):
                col = np.where(np.isnan(num[:, j]), self.medians_[c], num[:, j])
                num[:, j] = (col - self.means_[c]) / self.stds_[c]
            for j, c in enumerate(self.spec.binary):
                binary[:, j] = np.where(np.isnan(binary[:, j]), self.medians_[c], binary[:, j])
        blocks += [num, binary]
        if kind == "lr" and self.indicators_:
            blocks.append(X[self.indicators_].isna().to_numpy(dtype=np.float32))
        for c in self.spec.categorical:
            blocks.append(self._onehot(X[c], self.categories_[c]))
        return np.ascontiguousarray(np.hstack(blocks), dtype=np.float32)

    def describe(self) -> dict:
        return {
            "n_fit_rows": self.n_fit_rows_,
            "categories": self.categories_,
            "medians": self.medians_,
            "missing_indicators": self.indicators_,
            "scaling_mean": self.means_,
            "scaling_std": self.stds_,
        }
