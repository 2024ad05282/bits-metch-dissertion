"""Statistical tests for model comparisons (spec Phase 9).

- Paired bootstrap: two models evaluated on identical resamples; the difference's percentile CI
  and the two-sided p-value p = 2 * min(P(delta <= 0), P(delta >= 0)), capped at 1.
- Holm-Bonferroni adjustment within a family of comparisons (shared with the audit).
- ROC-AUC differences use fast DeLong (``evaluation.delong``).
"""

from __future__ import annotations

import numpy as np

from settlefail.audit.stats_tests import holm

__all__ = ["holm", "paired_bootstrap_p"]


def paired_bootstrap_p(delta_reps: np.ndarray) -> float:
    """Two-sided p-value from bootstrap replicates of a paired difference."""
    d = np.asarray(delta_reps, dtype=np.float64)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return float("nan")
    return float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))
