"""Logistic regression baseline (spec Phase 4).

L2-penalised logistic regression with ``class_weight="balanced"`` on the ``lr`` design matrix
(median-imputed, missing indicators, standard-scaled numerics, one-hot categoricals). C is chosen
on a log grid by val_tune PR-AUC; the model fitted on train at that C is kept (no refit on
validation rows).
"""

from __future__ import annotations

import logging
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from settlefail.evaluation.metrics import pr_auc, roc_auc

log = logging.getLogger(__name__)


def fit_logreg(
    X: np.ndarray, y: np.ndarray, C: float, max_iter: int, seed: int
) -> tuple[LogisticRegression, bool]:
    """Fit one model; returns it and whether lbfgs converged."""
    model = LogisticRegression(
        C=C, class_weight="balanced", max_iter=max_iter, random_state=seed, solver="lbfgs"
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X, y)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return model, converged


def tune_logreg(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_vt: np.ndarray,
    y_vt: np.ndarray,
    C_grid: list[float],
    max_iter: int,
    seed: int,
) -> tuple[LogisticRegression, pd.DataFrame]:
    """Fit every C on train, score val_tune, keep the C with the highest val_tune PR-AUC
    (ties go to the smaller C, i.e. stronger regularisation)."""
    rows, models = [], []
    for C in sorted(C_grid):
        t0 = time.perf_counter()
        model, converged = fit_logreg(X_tr, y_tr, C, max_iter, seed)
        p = model.predict_proba(X_vt)[:, 1]
        rows.append(
            {
                "C": C,
                "val_tune_pr_auc": pr_auc(y_vt, p),
                "val_tune_roc_auc": roc_auc(y_vt, p),
                "n_iter": int(np.max(model.n_iter_)),
                "converged": converged,
                "fit_seconds": time.perf_counter() - t0,
            }
        )
        models.append(model)
        log.info(
            "LR C=%g: val_tune PR-AUC %.4f (%d iterations%s)",
            C,
            rows[-1]["val_tune_pr_auc"],
            rows[-1]["n_iter"],
            "" if converged else ", NOT converged",
        )
    history = pd.DataFrame(rows)
    best = int(history["val_tune_pr_auc"].to_numpy().argmax())
    history["selected"] = np.arange(len(history)) == best
    return models[best], history
