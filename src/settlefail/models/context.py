"""Context selection for TabPFN (Phase 7). Every context comes from the train months only.

Strategies (spec Phase 7, step 3):

- ``full_train``: every train row (the main configuration; XGBoost trains on the same rows).
- ``random``: a uniform sample of ``k`` train rows (natural fail rate).
- ``failure_enriched``: ``k`` rows with a target fail share, stratified by month and
  ``asset_class`` (fails and non-fails are each allocated proportionally to the strata).
- ``nearest_neighbour``: cluster the rows to be scored (MiniBatchKMeans), take the ``k`` train
  rows nearest to each centroid in the standardised feature space, and top up with the nearest
  failed trades so that every context has a minimum fail share. Each cluster is scored with its
  own context.

Contexts whose fail share was changed on purpose get the spec's prior correction before
calibration (``prior_correct``): failure-enriched contexts from their fail share back to the
train rate; topped-up nearest-neighbour contexts from their fail share back to the share of the
k nearest rows before the top-up, so that only the artificial enrichment is removed and the
local fail rate of the neighbourhood is kept (decisions.md D-030).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from sklearn.cluster import MiniBatchKMeans


@dataclass
class Context:
    """One TabPFN context: positions into the train frame, plus what produced it."""

    name: str
    strategy: str
    rows: np.ndarray
    size: int
    rate: float | None = None
    cluster: int | None = None
    meta: dict = field(default_factory=dict)

    def fail_share(self, y_train: np.ndarray) -> float:
        return float(y_train[self.rows].mean())


def prior_correct(p: np.ndarray, pi: float, pi_c: float) -> np.ndarray:
    """Spec prior correction: scores from a context with fail share ``pi_c`` -> train rate ``pi``.

    p' = p(pi/pi_c) / (p(pi/pi_c) + (1-p)((1-pi)/(1-pi_c)))
    """
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    a = p * (pi / pi_c)
    b = (1 - p) * ((1 - pi) / (1 - pi_c))
    return a / (a + b)


def allocate(counts: np.ndarray, n: int) -> np.ndarray:
    """Largest-remainder allocation of ``n`` draws across strata, proportional to ``counts``."""
    counts = np.asarray(counts, dtype=np.int64)
    total = int(counts.sum())
    if n > total:
        raise ValueError(f"Cannot draw {n} rows from {total}")
    if n == 0 or total == 0:
        return np.zeros_like(counts)
    raw = counts * (n / total)
    base = np.floor(raw).astype(np.int64)
    order = np.argsort(-(raw - base), kind="stable")
    base[order[: n - int(base.sum())]] += 1
    return base


def stratified_sample(
    strata: np.ndarray, pool: np.ndarray, n: int, rng: np.random.Generator
) -> np.ndarray:
    """``n`` positions from ``pool``, proportionally allocated over ``strata[pool]``."""
    keys, inv = np.unique(strata[pool], return_inverse=True)
    take = allocate(np.bincount(inv, minlength=len(keys)), n)
    parts = [
        rng.choice(pool[inv == j], size=int(t), replace=False) for j, t in enumerate(take) if t
    ]
    return np.sort(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int64)


def full_train(n_train: int) -> Context:
    return Context("full_train", "full_train", np.arange(n_train), n_train)


def random_context(n_train: int, k: int, rng: np.random.Generator) -> Context:
    rows = np.sort(rng.choice(n_train, size=k, replace=False))
    return Context(f"random_{k}", "random", rows, k)


def failure_enriched(
    y: np.ndarray, strata: np.ndarray, k: int, rate: float, rng: np.random.Generator
) -> Context | None:
    """``k`` rows with a fail share of ``rate``; ``None`` if train has too few fails."""
    n_fail = int(round(k * rate))
    fails, nons = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if n_fail > len(fails) or k - n_fail > len(nons):
        return None
    rows = np.sort(
        np.concatenate(
            [
                stratified_sample(strata, fails, n_fail, rng),
                stratified_sample(strata, nons, k - n_fail, rng),
            ]
        )
    )
    return Context(f"failure_enriched_{k}_{rate:g}", "failure_enriched", rows, k, rate=rate)


def _sq_dist(Z: np.ndarray, sq: np.ndarray, c: np.ndarray) -> np.ndarray:
    return sq - 2.0 * (Z @ c) + float(c @ c)


def nearest_neighbour(
    Z_train: np.ndarray,
    y: np.ndarray,
    Z_score: np.ndarray,
    k: int,
    n_clusters: int,
    min_fail_share: float,
    seed: int,
    method: str = "topup",
) -> tuple[np.ndarray, list[Context]]:
    """Cluster the rows to score; one context of ``k`` train rows around each centroid.

    When the ``k`` nearest rows hold fewer fails than ``min_fail_share``:

    - ``topup`` (the spec's wording): the farthest non-fails are replaced by the nearest fails
      outside the neighbourhood. The added fails lie farther from the centroid than the
      non-fails they join, so inside the context distance tells fails from non-fails.
    - ``radius``: the nearest ``ceil(min_fail_share * k)`` fails, plus a uniform sample of the
      non-fails within the radius of the farthest of those fails. Both classes then cover the
      same neighbourhood (a case-control sample of that ball); ``natural_fail_share`` is the
      ball's own fail share, so the prior correction is exact.

    Returns the cluster label of every scored row and one context per non-empty cluster.
    Features must already be standardised with a train-fitted transform.
    """
    if method not in ("topup", "radius"):
        raise ValueError(f"Unknown nearest-neighbour method {method!r}")
    n_clusters = min(n_clusters, len(Z_score))
    km = MiniBatchKMeans(n_clusters=n_clusters, random_state=seed, n_init=3, batch_size=4096).fit(
        Z_score
    )
    labels = km.predict(Z_score)
    sq = np.einsum("ij,ij->i", Z_train, Z_train, dtype=np.float64)
    fails = np.flatnonzero(y == 1)
    need_total = math.ceil(min_fail_share * k)
    rng = np.random.default_rng([seed, 30, k])
    contexts = []
    for c_id, centre in enumerate(km.cluster_centers_.astype(np.float32)):
        if not np.any(labels == c_id):
            continue
        d2 = _sq_dist(Z_train, sq, centre)
        near = np.argpartition(d2, k - 1)[:k]
        natural = float(y[near].mean())  # fail share of the k nearest rows, before any top-up
        n_topped = 0
        need = need_total - int(y[near].sum())
        extra_meta: dict = {}
        if need > 0 and method == "radius" and len(fails):
            n_fail = min(need_total, len(fails))
            near_f = fails[np.argpartition(d2[fails], n_fail - 1)[:n_fail]]
            inside = d2 <= d2[near_f].max()
            ball_non = np.flatnonzero(inside & (y == 0))
            non = rng.choice(ball_non, size=min(k - n_fail, len(ball_non)), replace=False)
            fails_in = int((inside & (y == 1)).sum())
            n_topped = n_fail - int(y[near].sum())
            natural = fails_in / (fails_in + len(ball_non))
            near = np.concatenate([near_f, non])
            extra_meta = {"ball_rows": fails_in + len(ball_non), "ball_fails": fails_in}
        elif need > 0:
            extra_pool = fails[~np.isin(fails, near)]
            need = min(need, len(extra_pool))
            extra = extra_pool[np.argpartition(d2[extra_pool], need - 1)[:need]]
            non = near[y[near] == 0]
            keep_non = non[np.argsort(d2[non], kind="stable")[: len(non) - need]]
            near = np.concatenate([near[y[near] == 1], keep_non, extra])
            n_topped = need
        contexts.append(
            Context(
                f"nearest_neighbour_{k}",
                "nearest_neighbour",
                np.sort(near),
                k,
                cluster=c_id,
                meta={
                    "method": method,
                    "topped_up_fails": n_topped,
                    "natural_fail_share": natural,
                    "scored_rows": int((labels == c_id).sum()),
                    **extra_meta,
                },
            )
        )
    return labels, contexts
