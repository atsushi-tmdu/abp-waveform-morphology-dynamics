"""Validate the published-candidate Supplementary Data 1 parameter identity."""
import hashlib
import json
from pathlib import Path

import numpy as np

FILENAME = "FIXED_PARAMETERS_V0_31.json"
SHA256 = "1ed3dab73450fa03750e3896dab8e04a405de993626deec2da5954fc68420a7d"


def verify(path: Path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError(f"{FILENAME} SHA-256 mismatch; see docs/FIXED_PARAMETERS.md")
    doc = json.loads(raw)
    if doc["axis_order"] != [f"Q{i}" for i in range(1, 9)]:
        raise ValueError("Unexpected coordinate order")
    for key, field, hash_key, shape in (
        ("W_Q8", "matrix", "sha256_float64_le_row_major", (8, 8)),
        ("RW_q_D", "values", "sha256_float64_le", (8,)),
        ("OU_q_OU", "values", "sha256_float64_le", (8,)),
        ("OU_tau", "values", "sha256_float64_le", (1,)),
    ):
        component = doc[key]
        value = np.asarray(component[field], dtype="<f8")
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Unexpected shape or nonfinite values for {key}")
        if hashlib.sha256(value.tobytes()).hexdigest() != component[hash_key]:
            raise ValueError(f"Numerical SHA-256 mismatch for {key}")
        if key == "W_Q8":
            if not np.allclose(value, value.T, atol=1e-14, rtol=0) or np.any(np.linalg.eigvalsh(value) <= 0):
                raise ValueError("W_Q8 must be symmetric and positive definite")
        elif np.any(value <= 0):
            raise ValueError(f"{key} must be positive")
    return {"status":"MATCH", "file_sha256": SHA256, "axis_order": doc["axis_order"],
            "ou_tau_minutes": doc["OU_tau"]["values"][0]}
