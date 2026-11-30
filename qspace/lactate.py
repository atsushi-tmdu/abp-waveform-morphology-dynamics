"""Nonnegative ridge distance fitting and patient-macro evaluation for a prepared fold."""
import hashlib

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


def _fit_and_score(train, train_patients, train_distances, test, test_patients, test_distances, ridge):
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
    patient_scores = {patient: float(scores[patient_groups == patient].mean())
                      for patient in np.unique(patient_groups)}
    return weights, patient_scores


def fit_fold(train, train_patients, train_distances, test, test_patients, test_distances, ridge):
    """Fit and score one prepared patient-disjoint split."""
    weights, scores = _fit_and_score(train, train_patients, train_distances,
                                     test, test_patients, test_distances, ridge)
    return {"weights": weights.tolist(), "patient_macro_concordance": float(np.mean(list(scores.values()))),
            "evaluated_patients": len(scores)}


PENALTIES = (.0001, .001, .01, .1, 1., 10., 100.)


def fold_assignments(patients):
    def group(names, namespace, count):
        order = sorted(set(names), key=lambda key: (hashlib.sha256(f"{namespace}|{key}".encode()).digest(), key))
        return {key: rank % count for rank, key in enumerate(order)}

    outer = group(patients, "WF12_OUTER_V1", 5)
    inner = {fold: group([p for p in outer if outer[p] != fold],
                         f"WF12_INNER_V1|outer={fold}", 4) for fold in range(5)}
    return outer, inner


def select_penalty(scores):
    best = max(scores.values())
    return max(ridge for ridge, value in scores.items() if abs(value - best) <= 1e-12)


def nested(m0, m1, admissions, patients, distance):
    """Run the published primary concordance workflow from prepared features/distances."""
    n = len(patients)
    if (admissions.shape != (n,) or patients.shape != (n,) or len(np.unique(admissions)) != n
            or distance.shape != (n, n) or not np.isfinite(distance).all()
            or not np.allclose(distance, distance.T) or np.any(distance < 0)
            or any(x.ndim != 2 or len(x) != n for x in (m0, m1))):
        raise ValueError("Admissions, patient grouping, features and distances must align")
    order = np.argsort(admissions.astype(str), kind="stable")
    patients = patients[order].astype(str)
    distance = distance[np.ix_(order, order)]
    outer, inner = fold_assignments(patients)
    outer_rows = np.array([outer[p] for p in patients])
    predictions = {}
    selections = {}

    for name, features in (("M0", m0[order]), ("M1", m1[order])):
        predictions[name] = {}
        selections[name] = []
        for fold in range(5):
            outer_train = np.flatnonzero(outer_rows != fold)
            outer_test = np.flatnonzero(outer_rows == fold)
            inner_rows = np.array([inner[fold][patients[i]] for i in outer_train])
            scores = {}
            def fit(train, test, ridge):
                return _fit_and_score(features[train], patients[train], distance[np.ix_(train, train)],
                                      features[test], patients[test], distance[np.ix_(test, test)], ridge)[1]
            for ridge in PENALTIES:
                scores[ridge] = float(np.mean([
                    np.mean(list(fit(outer_train[inner_rows != i], outer_train[inner_rows == i], ridge).values()))
                    for i in range(4)
                ]))
            chosen = select_penalty(scores)
            selections[name].append(chosen)
            predictions[name].update(fit(outer_train, outer_test, chosen))

    if predictions["M0"].keys() != predictions["M1"].keys():
        raise ValueError("Held-out patient support differs between models")
    support = sorted(predictions["M0"])
    scores = np.array([[predictions[name][p] for p in support] for name in ("M0", "M1")])
    difference = scores[1] - scores[0]
    rng = np.random.Generator(np.random.PCG64(20261002))
    draws = rng.integers(0, len(support), size=(10000, len(support)))
    ci = np.quantile(difference[draws].mean(axis=1), [.025, .975])
    return {"admissions": n, "patients": len(outer), "scored_patients": len(support),
            "C_M0": float(scores[0].mean()), "C_M1": float(scores[1].mean()),
            "Delta_C": float(difference.mean()), "bootstrap_ci": ci.tolist(),
            "selected_penalties_by_outer_fold": selections}
