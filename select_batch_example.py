"""Standalone example of batch selection for active learning."""

from collections import Counter

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler


def select_batch(X_train, X_pool, sigma, groups, batch_size=5, group_cap=2):
    """Return zero-based pool indices in selection order.

    X_train and X_pool contain the same composition features. Each pool row
    has a vacancy formation energy uncertainty (sigma) and a B-site group label.
    The weights and group cap illustrate one acquisition rule.
    """
    scaler = StandardScaler().fit(X_train)
    train = scaler.transform(X_train)
    pool = scaler.transform(X_pool)
    sigma = np.asarray(sigma, dtype=float)
    if sigma.shape != (len(pool),) or len(groups) != len(pool):
        raise ValueError("Provide one uncertainty and one group label per candidate.")
    if not np.isfinite(sigma).all() or (sigma < 0).any():
        raise ValueError("Uncertainties must be finite and non-negative.")

    uncertainty = rankdata(sigma) / len(pool)
    coverage = rankdata(cdist(pool, train).min(axis=1)) / len(pool)
    selected = []
    counts = Counter()
    groups = list(groups)

    for _ in range(batch_size):
        # Use coverage for the first pick, then distance to the current batch.
        diversity = (rankdata(cdist(pool, pool[selected]).min(axis=1)) / len(pool)
                     if selected else coverage)
        score = 0.50 * uncertainty + 0.30 * coverage + 0.20 * diversity
        eligible = [i for i, g in enumerate(groups)
                    if i not in selected and counts[g] < group_cap]
        if not eligible:
            raise ValueError("Too few eligible candidates to fill the batch.")
        best = max(eligible, key=score.__getitem__)
        selected.append(best)
        counts[groups[best]] += 1
    return selected
