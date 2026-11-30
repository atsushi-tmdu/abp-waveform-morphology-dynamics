"""Observed and reference calculations on prepared physical-minute trajectories."""
import numpy as np

LAGS = (1, 2, 3, 5, 10, 15, 20, 30)


def pairs(times, lag):
    positions = {int(t): i for i, t in enumerate(times)}
    return np.array([
        (i, positions[t + lag]) for i, t in enumerate(times)
        if all(t + step in positions for step in range(1, lag + 1))
    ], dtype=int).reshape(-1, 2)


def excursion(q, weight):
    center = q[..., :max(2, int(.7 * q.shape[-2])), :].mean(axis=-2, keepdims=True)
    delta = q - center
    return np.sqrt(np.maximum(0, np.einsum("...ti,ij,...tj->...t", delta, weight, delta))).max(axis=-1)


def md_curve(times, q, errors, weight):
    values = []
    for lag in LAGS:
        left, right = pairs(times, lag).T
        if not len(left):
            return None
        change = q[..., right, :] - q[..., left, :]
        correction = np.einsum("tij,ji->t", errors[left] + errors[right], weight)
        squared = np.einsum("...ti,ij,...tj->...t", change, weight, change)
        values.append((squared - correction).mean(axis=-1))
    return np.stack(values, axis=-1)


def second_hour(times):
    first = (0 <= times) & (times < 60)
    second = (60 <= times) & (times < 120)
    if (first.sum() < 3 or second.sum() < 3 or not {0, 59, 60, 119} <= set(times)
            or np.count_nonzero(np.diff(times[first]) == 1) < 2):
        return None
    return second


def persistence(q, errors):
    change = np.diff(q, axis=-2)
    traces = np.trace(errors, axis1=-2, axis2=-1)
    squared = (change * change).sum(axis=-1) - traces[:-1] - traces[1:]
    eligible = (squared[..., :-1] > 0) & (squared[..., 1:] > 0)
    dot = (change[..., :-1, :] * change[..., 1:, :]).sum(axis=-1) + traces[1:-1]
    denominator = np.sqrt(np.maximum(0, squared[..., :-1]) * np.maximum(0, squared[..., 1:]))
    ratio = np.divide(dot, denominator, out=np.zeros_like(dot), where=eligible)
    count = eligible.sum(axis=-1)
    return np.divide((np.clip(ratio, -1, 1) * eligible).sum(axis=-1), count,
                     out=np.full(count.shape, np.nan), where=count > 0)


def predictive_scores(times, q, errors, diffusion, tau=None):
    mean, covariance = q[0].copy(), errors[0].copy()
    loss, nis = [], []
    eye = np.eye(q.shape[1])
    for gap, target, noise in zip(np.diff(times), q[1:], errors[1:], strict=True):
        rho = 1.0 if tau is None else np.exp(-gap / tau)
        scale = gap if tau is None else -0.5 * tau * np.expm1(-2 * gap / tau)
        prior_mean = q[0] + rho * (mean - q[0])
        prior = rho ** 2 * covariance + np.diag(diffusion * scale)
        obs_covariance = prior + noise
        chol = np.linalg.cholesky(obs_covariance)
        innovation = target - prior_mean
        normalized = np.linalg.solve(chol, innovation)
        squared = normalized @ normalized
        nis.append(squared / len(innovation))
        loss.append(.5 * (len(innovation) * np.log(2 * np.pi) + 2 * np.log(chol.diagonal()).sum() + squared))
        gain = np.linalg.solve(obs_covariance, prior).T
        mean = prior_mean + gain @ innovation
        remainder = eye - gain
        covariance = remainder @ prior @ remainder.T + gain @ noise @ gain.T
    return {"mean_nll": float(np.mean(loss)), "mean_nis_per_dimension": float(np.mean(nis))}


def random_walk(times, initial, errors, diffusion, paths, rng):
    draws = np.empty((paths, len(times), len(initial)))
    draws[:, 0] = initial
    factors = np.linalg.cholesky(errors)
    state = initial - rng.standard_normal((paths, len(initial))) @ factors[0].T
    for i, gap in enumerate(np.diff(times), 1):
        state += rng.standard_normal(state.shape) * np.sqrt(diffusion * gap)
        draws[:, i] = state + rng.standard_normal(state.shape) @ factors[i].T
    return draws


def summarize(times, q, errors, weight, rw, ou, tau, paths, rng):
    result = {
        "excursion": float(excursion(q, weight)), "persistence": float(persistence(q, errors)),
        "rw_predictive": predictive_scores(times, q, errors, rw),
        "ou_predictive": predictive_scores(times, q, errors, ou, tau),
    }
    selection = second_hour(times)
    if selection is not None:
        curve = md_curve(times[selection], q[selection], errors[selection], weight)
        if curve is not None:
            result["observed_msd"] = curve.tolist()
            if paths:
                sim = random_walk(times[selection], q[selection][0], errors[selection], rw, paths, rng)
                result["reference_msd"] = md_curve(times[selection], sim, errors[selection], weight).mean(0).tolist()
    if paths:
        sim = random_walk(times, q[0], errors, rw, paths, rng)
        result["reference_excursion"] = float(np.median(excursion(sim, weight)))
        result["reference_persistence"] = float(np.nanmedian(persistence(sim, errors)))
    return result


def o3_base(beat_q, count_law):
    """Compute the fixed base error covariance. Multiplier fitting is separate."""
    if beat_q.ndim != 2 or beat_q.shape[1] != 8 or len(beat_q) < 2:
        raise ValueError("Need an array of at least two eight-coordinate beats")
    dispersion = np.cov(beat_q, rowvar=False)
    trace = np.trace(dispersion)
    shape = .95 * (8 * dispersion / trace) + .05 * np.eye(8) if trace > 0 else np.eye(8)
    a, b = count_law
    return np.exp(a + b * np.log(np.clip(len(beat_q), 6, 189) / 32)) * shape
