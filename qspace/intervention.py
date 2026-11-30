"""Patient-level pointwise and event-multiplicity cluster bootstrap engines."""
import hashlib

import numpy as np

REPLICATES = 10_000
EVENT_CLASS = {"norepinephrine": "initiation", "crystalloid": "crystalloid_bolus_c1"}


def frozen_seed(label, base):
    return (base + int(hashlib.sha256(label.encode()).hexdigest()[:16], 16)) % (2**63 - 1)


def trajectory_ci(centered, patients, seed, replicates=REPLICATES):
    rows = np.stack([np.median(centered[patients == p], axis=0) for p in np.unique(patients)])
    rng = np.random.Generator(np.random.PCG64(seed))
    n = len(rows)
    draws = rng.integers(0, n, size=(replicates, n))
    estimates = np.concatenate([np.median(rows[draws[i:i+250]], axis=1) for i in range(0, replicates, 250)])
    return np.quantile(estimates, [.025, .975], axis=0)


def clustered_event_ci(values, patients, seed, replicates=REPLICATES):
    _, groups = np.unique(patients, return_inverse=True)
    n = int(groups.max()) + 1
    rng = np.random.Generator(np.random.PCG64(seed))
    order = np.argsort(values, axis=0, kind="stable")
    result = np.empty((replicates, values.shape[1]))
    weights = np.full(n, 1 / n)
    for start in range(0, replicates, 250):
        count = rng.multinomial(n, weights, size=min(250, replicates - start))
        total = count[:, groups].sum(axis=1)
        lo, hi = (total - 1) // 2, total // 2
        for j, indices in enumerate(order.T):
            cumulative = np.cumsum(count[:, groups[indices]], axis=1)
            a = (cumulative > lo[:, None]).argmax(axis=1)
            b = (cumulative > hi[:, None]).argmax(axis=1)
            result[start:start+len(a), j] = (values[indices[a], j] + values[indices[b], j]) / 2
    return np.quantile(result, [.025, .975], axis=0)
