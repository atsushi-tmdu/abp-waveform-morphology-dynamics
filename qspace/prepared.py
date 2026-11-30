"""Reconstruction, cohort intersections and prepared clinical summaries."""
import numpy as np

from . import intervention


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


def interventions(patients, values, therapy=None):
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
    result = {"patients_input": len(groups), "trajectory_events": int(complete.sum()),
            "trajectory_patients": len(complete_patients),
            "trajectory": np.median(trajectory, axis=0).tolist() if trajectory else None,
            "post_events": int(supports.sum()), "post_patients": len(np.unique(patients[supports])),
            "post_contrast": np.median(post - pre, axis=0).tolist() if supports.any() else None}

    if therapy is not None:
        event_class = intervention.EVENT_CLASS[therapy]
        token = f"MIMIC|{therapy}|{event_class}|RADIAL_CONFIRMED|POST_10_15|ALL_EVENT"
        if len(complete_patients) >= 10:
            seed = intervention.frozen_seed(therapy, 60120260925)
            result["trajectory_pointwise_ci"] = intervention.trajectory_ci(
                centered, patients[complete], seed).tolist()
        if result["post_patients"] >= 10:
            seed = intervention.frozen_seed(token, 60120260924)
            result["post_pointwise_ci"] = intervention.clustered_event_ci(
                post - pre, patients[supports], seed).tolist()
    return result


def lactate_saved(document):
    fields = ("axis", "admissions", "patients", "C_M0", "C_M1", "Delta_C")
    summary = [{field: row[field] for field in fields} for row in document["axes"]]
    for row in summary:
        if not np.isclose(row["C_M1"] - row["C_M0"], row["Delta_C"], atol=2e-6, rtol=0):
            raise ValueError("Stored concordance difference fails audit")
    return {"axes": summary, "primary_bootstrap_ci": document["primary"]["bootstrap_ci"]}


PHASE_GRIDS = (32, 60, 64, 68, 128)


def common_native_positions(duration):
    """Integer offsets shared by the right-open SM12 grids."""
    smallest = min(PHASE_GRIDS)
    return np.arange(duration * (smallest - 1) // smallest + 1)


def round_trip(samples, phase_points):
    """Return RMSE on shared native positions, with the right boundary as input."""
    original = np.asarray(samples, dtype=float)
    if original.ndim != 1 or len(original) < 2 or not np.isfinite(original).all():
        raise ValueError("Expect finite samples from the left through the right beat boundary")
    if phase_points not in PHASE_GRIDS:
        raise ValueError(f"Phase grid must be one of {PHASE_GRIDS}")

    duration = len(original) - 1
    native = np.arange(duration + 1)
    grid = np.arange(phase_points) * duration / phase_points
    shared = common_native_positions(duration)
    # The right sample brackets forward interpolation; it is never evaluated.
    # NaN sentinels make an out-of-support query fail instead of extending an endpoint.
    sampled = np.interp(grid, native, original, left=np.nan, right=np.nan)
    restored = np.interp(shared, grid, sampled, left=np.nan, right=np.nan)
    if not np.isfinite(restored).all():
        raise ValueError("Round-trip query lies outside the interpolation support")
    return float(np.sqrt(np.mean((restored - original[shared]) ** 2)))


def covariance_representation(waves):
    """Ordinary effective rank and d95 of a prepared waveform matrix."""
    spectrum = np.maximum(np.linalg.eigvalsh(np.cov(waves, rowvar=False)), 0)[::-1]
    positive = spectrum[spectrum > 0]
    if not len(positive):
        raise ValueError("Covariance has no positive spectrum")
    mass = positive / positive.sum()
    return {"effective_rank": float(np.exp(-np.sum(mass * np.log(mass)))),
            "d95": int(np.searchsorted(np.cumsum(mass), .95) + 1)}
