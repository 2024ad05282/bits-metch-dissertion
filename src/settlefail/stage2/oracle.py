"""The oracle (uses labels, so it is a ceiling, not a method).

It reviews failing trades only, each with the correct action (the action mapped from its true
``fail_reason``), ranked by ``(E[a, r*] × L_{r*} − K_a) / hours_a`` with the true reason r*.
Only trades with a positive value are queued (a review that cannot pay is never worth taking).
It then goes through the same greedy hours fill as every method.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from settlefail.stage2.config import ACTING, NO_ACTION, s2
from settlefail.stage2.simulate import Truth


def oracle_queue(truth: Truth, cfg) -> pd.DataFrame:
    r2a = s2(cfg)["reason_to_action"]
    reasons = list(cfg["targets"]["reason_classes"])
    a_of_r = np.array([ACTING.index(r2a[r]) for r in reasons])
    n = len(truth.failed)
    a = np.where(truth.failed, a_of_r[np.maximum(truth.r_idx, 0)], -1)
    rows = np.arange(n)
    e = np.where(truth.failed, truth.eff[np.maximum(a, 0), np.maximum(truth.r_idx, 0)], 0.0)
    k = truth.k[rows, np.maximum(a, 0)]
    h = truth.hours[np.maximum(a, 0)]
    value = np.where(truth.failed, (e * truth.loss_true - k) / h, -np.inf)
    queued = truth.failed & (value > 0)
    action = np.where(queued, np.asarray(ACTING, dtype=object)[np.maximum(a, 0)], NO_ACTION)
    return pd.DataFrame(
        {
            "action": action.astype(object),
            "tier": np.where(queued, 2, 0).astype(np.int8),
            "hours": np.where(queued, h, 0.0),
            "rank_value": np.where(queued, value, np.nan),
        }
    )
