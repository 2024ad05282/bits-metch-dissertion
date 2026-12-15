"""Phase 6: probability calibration on val_cal with day-blocked cross-fitting.

For each binary model, two calibrators are compared:

- **Platt** (sigmoid): p' = 1 / (1 + exp(-(a * logit(p) + b))), fitted by maximum likelihood
  on the logit of the raw score (raw scores are probabilities, so the logit is the natural
  scale);
- **isotonic**: a non-decreasing step function of the raw score (clipped outside the range;
  outputs kept within [1e-6, 1 - 1e-6]).

Settlement days of val_cal are assigned at random (seeded) to 5 folds. Each fold is calibrated
by a calibrator fitted on the other four folds, giving honest out-of-fold (OOF) calibrated
scores for every val_cal trade. The method with the lower OOF Brier score is selected and refit
on all of val_cal; that refit is the calibrator applied to test.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression

log = logging.getLogger(__name__)

CLIP = 1e-6
METHODS = ("platt", "isotonic")


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), CLIP, 1 - CLIP)
    return np.log(p) - np.log1p(-p)


@dataclass
class Platt:
    a: float = 1.0
    b: float = 0.0

    def fit(self, p: np.ndarray, y: np.ndarray) -> Platt:
        z = logit(p)
        y = np.asarray(y, dtype=np.float64)

        def nll(theta: np.ndarray) -> tuple[float, np.ndarray]:
            t = theta[0] * z + theta[1]
            # log(1 + exp(t)) - y * t, computed stably
            loss = np.logaddexp(0.0, t) - y * t
            g = expit(t) - y
            return float(loss.sum()), np.array([float(g @ z), float(g.sum())])

        res = minimize(nll, x0=np.array([1.0, 0.0]), jac=True, method="L-BFGS-B")
        self.a, self.b = float(res.x[0]), float(res.x[1])
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        return expit(self.a * logit(p) + self.b)


@dataclass
class Isotonic:
    model: IsotonicRegression = field(
        default_factory=lambda: IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    )

    def fit(self, p: np.ndarray, y: np.ndarray) -> Isotonic:
        self.model.fit(np.asarray(p, dtype=np.float64), np.asarray(y, dtype=np.float64))
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        # a step at exactly 0 or 1 would claim certainty; keep probabilities inside (0, 1)
        return np.clip(self.model.predict(np.asarray(p, dtype=np.float64)), CLIP, 1 - CLIP)


def make_calibrator(method: str) -> Platt | Isotonic:
    if method == "platt":
        return Platt()
    if method == "isotonic":
        return Isotonic()
    raise ValueError(f"Unknown calibration method {method!r}")


def day_folds(day: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Fold per row: whole settlement days are assigned at random to balanced folds."""
    n_days = int(day.max()) + 1
    order = np.random.default_rng(seed).permutation(n_days)
    fold_of_day = np.empty(n_days, dtype=np.int64)
    fold_of_day[order] = np.arange(n_days) % n_folds
    return fold_of_day[day]


def cross_fit(p: np.ndarray, y: np.ndarray, folds: np.ndarray, method: str) -> np.ndarray:
    """Out-of-fold calibrated scores."""
    out = np.empty(len(p), dtype=np.float64)
    for f in np.unique(folds):
        test = folds == f
        cal = make_calibrator(method).fit(p[~test], y[~test])
        out[test] = cal.predict(p[test])
    return out


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))
