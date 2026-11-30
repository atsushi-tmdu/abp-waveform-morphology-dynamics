"""Reconstruction, cohort intersections and prepared clinical summaries."""
import numpy as np


def reconstruction(waves, basis, center):
    centered = waves - center
    denominator = (centered ** 2).sum(axis=1)
    if np.any(denominator <= 0):
        raise ValueError("Reconstruction requires nonzero distance from the frozen centre")
    residual = centered - (centered @ basis) @ basis.T
    squared = (residual ** 2).sum(axis=1)
    return {"N": len(waves), "median_r2": float(np.median(1 - squared / denominator)),
            "median_rms": float(np.median(np.sqrt(squared / waves.shape[1])))}


def cohorts(rosters):
    sets = {name: set(items) for name, items in rosters.items()}
    if any(len(sets[name]) != len(items) for name, items in rosters.items()):
        raise ValueError("Roster has duplicate identities")
    return {"counts": {name: len(items) for name, items in sets.items()},
            "intersections": {a: {b: len(x & y) for b, y in sets.items()} for a, x in sets.items()}}


def interventions(patients, values):
    if values.shape != (len(patients), 45, 8):
        raise ValueError("Expect event states on minutes -15 through +29")
    groups = np.unique(patients)
    complete = np.isfinite(values).all(axis=(1, 2))
    centered = values[complete] - values[complete, 15:16]
    complete_patients = np.unique(patients[complete])
    trajectory = [np.median(centered[patients[complete] == key], axis=0) for key in complete_patients]
    before, after = values[:, 10:15], values[:, 25:30]
    good_before = np.isfinite(before).all(axis=2)
    good_after = np.isfinite(after).all(axis=2)
    supports = (good_before.sum(1) >= 3) & (good_after.sum(1) >= 3)
    post = np.nanmedian(np.where(good_after[supports, :, None], after[supports], np.nan), axis=1)
    pre = np.nanmedian(np.where(good_before[supports, :, None], before[supports], np.nan), axis=1)
    return {"patients_input": len(groups), "trajectory_events": int(complete.sum()),
            "trajectory_patients": len(complete_patients),
            "trajectory": np.median(trajectory, axis=0).tolist() if trajectory else None,
            "post_events": int(supports.sum()), "post_patients": len(np.unique(patients[supports])),
            "post_contrast": np.median(post - pre, axis=0).tolist() if supports.any() else None}


def lactate_saved(document):
    fields = ("axis", "admissions", "patients", "C_M0", "C_M1", "Delta_C")
    summary = [{field: row[field] for field in fields} for row in document["axes"]]
    for row in summary:
        if not np.isclose(row["C_M1"] - row["C_M0"], row["Delta_C"], atol=2e-6, rtol=0):
            raise ValueError("Stored concordance difference fails audit")
    return {"axes": summary, "primary_bootstrap_ci": document["primary"]["bootstrap_ci"]}


def round_trip(samples, phase_points):
    original = np.asarray(samples, dtype=float)
    if original.ndim != 1 or len(original) < 2 or phase_points < 2 or not np.isfinite(original).all():
        raise ValueError("Expect a finite native beat and at least two phase points")
    source_phase = np.arange(len(original)) / len(original)
    grid = np.arange(phase_points) / phase_points
    common = source_phase <= grid[-1]
    restored = np.interp(source_phase[common], grid, np.interp(grid, source_phase, original))
    return float(np.sqrt(np.mean((restored - original[common]) ** 2)))


def covariance_representation(waves):
    """Ordinary effective rank and d95 of a prepared waveform matrix."""
    spectrum = np.maximum(np.linalg.eigvalsh(np.cov(waves, rowvar=False)), 0)[::-1]
    positive = spectrum[spectrum > 0]
    if not len(positive):
        raise ValueError("Covariance has no positive spectrum")
    mass = positive / positive.sum()
    return {"effective_rank": float(np.exp(-np.sum(mass * np.log(mass)))),
            "d95": int(np.searchsorted(np.cumsum(mass), .95) + 1)}
