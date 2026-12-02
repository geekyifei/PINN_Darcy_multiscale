"""Shared data split for the exp2 50k ln K regression sweep."""

from __future__ import annotations

import numpy as np


def build_samples(reference: dict, train_frac: float = 0.8,
                  sample_seed: int = 0) -> dict[str, np.ndarray]:
    """Random 80/20 node split, identical for every architecture and seed."""
    n_total = reference["x_ref"].shape[0]
    k = int(max(1, min(int(round(train_frac * n_total)), n_total)))
    if k >= n_total:
        idx_train = np.arange(n_total)
        idx_test = np.empty(0, dtype=np.int64)
    else:
        rng = np.random.default_rng(sample_seed)
        idx_train = np.sort(rng.choice(n_total, k, replace=False))
        mask = np.ones(n_total, dtype=bool)
        mask[idx_train] = False
        idx_test = np.flatnonzero(mask)
    return dict(idx_train=idx_train, idx_test=idx_test, n_total=n_total)
