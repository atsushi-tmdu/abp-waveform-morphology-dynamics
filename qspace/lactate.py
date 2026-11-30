"""Nonnegative ridge distance fitting and patient-macro evaluation for a prepared fold."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def triplets(patients, clinical):
    near_far = []
    for anchor in range(len(patients)):
        candidates = np.flatnonzero(patients != patients[anchor])
        for index, left in enumerate(candidates):
            for right in candidates[index + 1:]:
                if patients[left] == patients[right]:
                    continue
                a, b = clinical[anchor, [left, right]]
                if abs(a - b) <= 1e-12 * max(1., abs(a), abs(b)):
                    continue
                near, far = (left, right) if a < b else (right, left)
                near_far.append((anchor, near, far))
    if not near_far:
        raise ValueError("No eligible triplets")
    return np.asarray(near_far)


def optimize(features, ordered, ridge):
    def objective(weight):
        loss, gradient = 0., np.zeros_like(weight)
        for start in range(0, len(ordered), 65536):
            a, b, c = ordered[start:start + 65536].T
            contrast = (features[a] - features[b]) ** 2 - (features[a] - features[c]) ** 2
            score = contrast @ weight
            loss += np.logaddexp(0., score).sum()
            gradient += contrast.T @ expit(score)
        return (loss / len(ordered) + ridge * np.dot(weight, weight) / 2,
                gradient / len(ordered) + ridge * weight)

    width = features.shape[1]
    fitted = minimize(objective, np.full(width, 1 / width), method="L-BFGS-B", jac=True,
                      bounds=[(0., None)] * width,
                      options={"maxiter": 2000, "maxfun": 50000, "ftol": 1e-12,
                               "gtol": 1e-8, "maxls": 50, "maxcor": 20})
    if not fitted.success or not np.isfinite(fitted.x).all():
        raise RuntimeError(f"Distance fit failed: {fitted.message}")
    return fitted.x


def fit_fold(train, train_patients, train_distances, test, test_patients, test_distances, ridge):
    """Fit one frozen split at an already selected ridge penalty."""
    if (train.ndim != 2 or test.ndim != 2 or train.shape[1] != test.shape[1] or
        len(train) < 2 or not np.isfinite(ridge) or ridge < 0 or
        np.intersect1d(train_patients, test_patients).size):
        raise ValueError("Inconsistent features, penalty, or patient-disjoint split")
    for x, patients, distances in ((train, train_patients, train_distances),
                                   (test, test_patients, test_distances)):
        if (len(patients) != len(x) or distances.shape != (len(x), len(x))
            or not np.isfinite(x).all() or not np.isfinite(distances).all()):
            raise ValueError("Inconsistent feature/cohort or distance arrays")
    center, scale = train.mean(axis=0), train.std(axis=0, ddof=1)
    scale[scale == 0] = 1.
    x = (test - center) / scale
    weights = optimize((train - center) / scale, triplets(train_patients, train_distances), ridge)
    a, b, c = triplets(test_patients, test_distances).T
    near = ((x[a] - x[b]) ** 2) @ weights
    far = ((x[a] - x[c]) ** 2) @ weights
    ties = np.abs(near - far) <= 1e-12 * np.maximum(1, np.maximum(np.abs(near), np.abs(far)))
    gains = np.where(ties, .5, near < far)
    anchor = np.unique(a)
    scores = np.array([gains[a == i].mean() for i in anchor])
    patient_groups = test_patients[anchor]
    concordance = np.mean([scores[patient_groups == patient].mean() for patient in np.unique(patient_groups)])
    return {"weights": weights.tolist(), "patient_macro_concordance": float(concordance),
            "evaluated_patients": len(np.unique(patient_groups))}
