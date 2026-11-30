"""Paired scalar and waveform comparisons from prepared eligible edges."""
import numpy as np


def paired_stats(values, seed, nboot):
    rng = np.random.Generator(np.random.PCG64(seed))
    sample = rng.integers(0, len(values), size=(nboot, len(values)))
    median = np.median(values)
    lo, hi = np.quantile(np.median(values[sample], axis=1), [.025, .975])
    return dict(N=len(values), estimate=float(median), ci_low=float(lo), ci_high=float(hi))


def edge_pairs(archive, basis=None):
    pairs = []
    for patient in range(len(archive.files) // 2):
        values = [archive[f"{patient}_{rhythm}_0"] for rhythm in (0, 1)]
        size = basis.shape[0] if basis is not None else 8
        if any(v.ndim != 2 or v.shape[1] != size or not len(v) or not np.isfinite(v).all() for v in values):
            raise ValueError("Every patient needs two nonempty finite edge matrices")
        pairs.append([v @ basis if basis is not None else v for v in values])
    if not pairs or 2 * len(pairs) != len(archive.files):
        raise ValueError("Expect consecutive zero-based patient indices and two rhythms")
    return pairs


def displacement(pairs, seed, nboot):
    contrasts = np.array([np.median(np.linalg.norm(af, axis=1)) -
                          np.median(np.linalg.norm(sinus, axis=1)) for af, sinus in pairs])
    return paired_stats(contrasts, seed, nboot)


def rr_scalar(observed, predicted, seed=2026092306):
    if len(observed) != len(predicted):
        raise ValueError("Paired supports must agree")
    residual = []
    for y, p in zip(observed, predicted, strict=True):
        if any(a.shape != b.shape for a, b in zip(y, p, strict=True)):
            raise ValueError("Predictors must align to the same edges")
        residual.append([a - b for a, b in zip(y, p, strict=True)])
    return {name: displacement(series, seed, 10000) for name, series in
            (("observed", observed), ("predicted", predicted), ("residual", residual))}


def phase_rms(pairs):
    second_moments = np.array([[np.mean(edges ** 2, axis=0) for edges in pair] for pair in pairs])
    rms = np.sqrt(second_moments.mean(axis=0))
    return {"af": rms[0].tolist(), "sinus": rms[1].tolist(), "contrast": (rms[0] - rms[1]).tolist()}


def crossfit_rr(changes, slopes):
    """Predict increments from prepared RR deltas and per-patient rhythm fits."""
    slopes = np.asarray(slopes, dtype=float)
    if slopes.shape != (len(changes), 2, 2, 8) or len(changes) < 2 or not np.isfinite(slopes).all():
        raise ValueError("Need two 2-by-8 slope matrices per paired patient")
    per_patient = slopes.mean(axis=1)
    maps = (per_patient.sum(axis=0) - per_patient) / (len(changes) - 1)
    return [[delta @ fit for delta in patient] for patient, fit in zip(changes, maps, strict=True)]
