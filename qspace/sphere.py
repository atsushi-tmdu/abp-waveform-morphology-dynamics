"""One-minute displacement checks for the SM12 spherical reference models.

M1 uses isotropic innovations. M2 fits the innovation covariance to the
observed moment after subtracting observation error. The reported matching
decision uses M2 on the frozen Development cohort.
"""
import hashlib

import numpy as np


SEED = 2026121401


def generator(*keys):
    # Preserve the stream assignment by model, patient index and batch.
    digest = hashlib.sha256(str((SEED, keys)).encode()).digest()
    seed = int.from_bytes(digest[:16], "big")
    return np.random.Generator(np.random.PCG64(seed))


def compute_s(target, operators, w):
    """Fit the symmetric M2 innovation covariance to the mean moment operator."""
    operator = np.mean(operators, axis=0)
    fitted = np.linalg.solve(operator, target.ravel()).reshape(8, 8)
    fitted = (fitted + fitted.T) / 2
    values, vectors = np.linalg.eigh(fitted)
    if values[0] < -1e-10 * np.max(abs(values)):
        raise ValueError("M2_FITTED_COVARIANCE_INDEFINITE")
    return (vectors * np.maximum(values, 0)) @ vectors.T, values


def geodesic_projection(x, g, z=None, chi=None):
    """Return the eight coordinates after a geodesic step on the radius-8 sphere.

    x and g are the projected starting position and ambient innovation. For M1,
    z and chi supply the parallel component and remaining squared norm of the
    innovation in the orthogonal complement of the eight-coordinate basis.
    """
    dot = np.sum(x * g, axis=-1)
    norm2 = np.sum(g * g, axis=-1)
    if z is not None:
        dot += np.sqrt(np.maximum(0, 64 - np.sum(x * x, axis=-1))) * z
        norm2 += z * z + chi
    tangent = g - dot[..., None] * x / 64
    theta = np.sqrt(np.maximum(0, norm2 - dot * dot / 64)) / 8
    return (np.cos(theta)[..., None] * x
            + np.sinc(theta / np.pi)[..., None] * tangent)


def synthesized():
    """Check the projected update against an explicit ambient-space update."""
    rng = generator("synthetic")
    basis = np.linalg.qr(rng.normal(size=(63, 8)))[0]
    wave = rng.normal(size=(30, 63))
    wave *= 8 / np.linalg.norm(wave, axis=1, keepdims=True)
    ambient = rng.normal(size=(30, 8)) * .03
    x = wave @ basis
    projected = geodesic_projection(x, ambient)
    tangent = ambient @ basis.T
    tangent -= np.sum(tangent * wave, axis=1, keepdims=True) * wave / 64
    theta = np.linalg.norm(tangent, axis=1) / 8
    direct = np.cos(theta)[:, None] * wave + np.sinc(theta / np.pi)[:, None] * tangent
    assert np.max(abs(projected - direct @ basis)) < 1e-12
    assert np.max(abs(np.linalg.norm(direct, axis=1) - 8)) < 1e-12

    full = rng.normal(size=(30, 63)) * .04
    orthogonal = wave - x @ basis.T
    orthogonal_noise = full - (full @ basis) @ basis.T
    z = (np.sum(orthogonal * orthogonal_noise, axis=1)
         / np.linalg.norm(orthogonal, axis=1))
    chi = np.sum(orthogonal_noise ** 2, axis=1) - z * z
    tangent = full - np.sum(full * wave, axis=1, keepdims=True) * wave / 64
    theta = np.linalg.norm(tangent, axis=1) / 8
    direct = np.cos(theta)[:, None] * wave + np.sinc(theta / np.pi)[:, None] * tangent
    assert np.max(abs(geodesic_projection(x, full @ basis, z, chi) - direct @ basis)) < 1e-12
    assert np.array_equal(geodesic_projection(x, np.zeros_like(x)), x)
    print("Synthetic explicit sphere / projected step parity passed.", flush=True)


def _simulate_model(model, prepared, basis, center, weight, variance, factor):
    """Simulate eight batches per patient and aggregate with equal patient weights."""
    corrected_moments, patient_rms = [], []
    rejected = np.zeros(8, dtype=int)
    trials = np.zeros(8, dtype=int)
    for patient, (times, q, errors) in enumerate(prepared):
        idx = np.flatnonzero(np.diff(times) == 1)
        start = q[idx] + center @ basis
        start_factor = np.linalg.cholesky(errors[idx])
        end_factor = np.linalg.cholesky(errors[idx + 1])
        moments, rms = [], []
        for batch in range(8):
            rng = generator("dev_matching", model, patient, batch)
            shape = (8, len(idx), 8)

            def noise(cholesky):
                return np.einsum("bni,nji->bnj", rng.normal(size=shape), cholesky)

            # Draw a latent starting state conditional on lying inside the projected ball.
            state = start - noise(start_factor)
            outside = np.sum(state * state, axis=-1) > 64
            rejected[batch] += int(outside.sum())
            trials[batch] += outside.size
            for _ in range(32):
                if not outside.any():
                    break
                proposal = start - noise(start_factor)
                state[outside] = proposal[outside]
                outside = np.sum(state * state, axis=-1) > 64
            if outside.any():
                raise ValueError("INITIAL_CONDITIONAL_SAMPLER_FAILED")

            innovation = rng.normal(size=shape)
            if model == "M1":
                z = rng.normal(size=shape[:-1]) * np.sqrt(variance)
                chi = rng.chisquare(54, size=shape[:-1]) * variance
                end = geodesic_projection(state, innovation * np.sqrt(variance), z, chi)
            else:
                end = geodesic_projection(state, innovation @ factor.T)
            delta = (end - start + noise(end_factor)).reshape(-1, 8)
            moment = delta.T @ delta / len(delta)
            rms.append(np.sqrt(np.trace(weight @ moment)))
            moments.append(moment - (errors[idx] + errors[idx + 1]).mean(0))
        corrected_moments.append(moments)
        patient_rms.append(rms)
    return (np.mean(corrected_moments, axis=0), np.median(patient_rms, axis=0),
            rejected, trials)


def calibrate(prepared, basis, center, W):
    """Fit the reference models and evaluate the prespecified Development criteria."""
    prepared = list(prepared)
    if len(prepared) != 400:
        raise ValueError("M1/M2 require the frozen Development 400 patient order")

    values, vectors = np.linalg.eigh(W)
    weight_root = (vectors * np.sqrt(values)) @ vectors.T
    covariances, operators, mean_projections = [], [], []
    observed_rms, corrected_msd = [], []
    for times, q, errors in prepared:
        idx = np.flatnonzero(np.diff(times) == 1)
        delta = q[idx + 1] - q[idx]
        error_sum = errors[idx] + errors[idx + 1]
        observed_rms.append(np.sqrt(np.einsum("ni,ij,nj->n", delta, W, delta).mean()))
        covariance = delta.T @ delta / len(delta) - error_sum.mean(0)
        covariances.append(covariance)
        corrected_msd.append(np.trace(W @ covariance))
        position = q[idx] + center @ basis
        projection = np.eye(8) - np.einsum("ni,nj->nij", position, position) / 64
        operator = np.einsum("nik,njl->ijkl", projection, projection).reshape(64, 64)
        operators.append(operator / len(projection))
        mean_projections.append(projection.mean(0))

    target = np.mean(covariances, axis=0)
    trace = float(np.mean(corrected_msd))
    if trace <= 0:
        raise ValueError("NONPOSITIVE_DEVELOPMENT_TRACE")
    covariance, _ = compute_s(target, operators, W)
    variance = trace / np.trace(W @ np.mean(mean_projections, axis=0))
    values, vectors = np.linalg.eigh(covariance)
    factor = vectors * np.sqrt(np.maximum(values, 0))
    weighted_target = weight_root @ target @ weight_root

    def spectrum(matrix):
        values = np.linalg.eigvalsh(matrix)
        return values / values.sum()

    diagnostics = []
    for model in ("M1", "M2"):
        batches, rms, rejected, trials = _simulate_model(
            model, prepared, basis, center, W, variance, factor
        )
        overall = np.mean(batches, axis=0)
        weighted = weight_root @ overall @ weight_root
        batch_msd = np.trace(W @ batches, axis1=1, axis2=2)
        relative_cov = [
            np.linalg.norm(weight_root @ batch @ weight_root - weighted_target)
            / np.linalg.norm(weighted_target) for batch in batches
        ]
        relative_spectrum = [
            np.linalg.norm(spectrum(weight_root @ batch @ weight_root) - spectrum(weighted_target))
            / np.linalg.norm(spectrum(weighted_target)) for batch in batches
        ]
        # Each criterion has a bound for the estimate and one for its Monte Carlo SE.
        records = [
            ("projected_ball_initial_rejection", rejected.sum() / trials.sum(),
             .01, rejected / trials, .002),
            ("median_patient_weighted_RMS_relative_error",
             abs(float(np.mean(rms)) / np.median(observed_rms) - 1),
             .10, rms / np.median(observed_rms) - 1, .02),
            ("corrected_MSD_relative_error", abs(float(np.trace(W @ overall)) / trace - 1),
             .10, batch_msd / trace - 1, .02),
            ("weighted_covariance_relative_Frobenius",
             np.linalg.norm(weighted - weighted_target) / np.linalg.norm(weighted_target),
             .25, relative_cov, .05),
            ("normalized_eigenspectrum_relative_L2",
             np.linalg.norm(spectrum(weighted) - spectrum(weighted_target))
             / np.linalg.norm(spectrum(weighted_target)), .25, relative_spectrum, .05),
        ]
        for name, estimate, limit, batch_values, se_limit in records:
            se = float(np.std(batch_values, ddof=1) / np.sqrt(len(batch_values)))
            status = "PASS" if estimate <= limit and se <= se_limit else "FAIL"
            diagnostics.append([model, name, float(estimate), limit, se, se_limit, status])
        print("Development matching finished", model, flush=True)
        if model == "M2":
            m2 = {
                "observed_RMS": float(np.median(observed_rms)),
                "simulated_RMS": float(np.mean(rms)),
                "observed_corrected_MSD": trace,
                "simulated_corrected_MSD": float(np.trace(W @ overall)),
                "simulated_covariance": overall.tolist(),
            }

    passed = all(row[-1] == "PASS" for row in diagnostics if row[0] == "M2")
    return {
        "development_matching_gate": "PASS" if passed else "FAIL",
        "M2_diagnostics": m2,
        "columns": ["model", "criterion", "estimate", "maximum_allowed",
                    "mc_se", "maximum_mc_se", "status"],
        "diagnostics": diagnostics,
    }
