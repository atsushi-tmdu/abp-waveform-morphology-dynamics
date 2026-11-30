"""Figure 5b primary aggregate from the authenticated WF5 sealed stage."""
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from .rhythm import paired_stats

COMBINED_MAGIC = b"WF5_AF_SINUS_SEALED_COMBINED_V0_1\0"
SEGMENT_MAGIC = b"WF5_AF_SINUS_SEALED_SEGMENT_V0_1\0"
RHYTHMS = ("CONFIRMED_AF", "CONFIRMED_SINUS")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_exact(stream, size):
    out = stream.read(size)
    if len(out) != size:
        raise ValueError("Truncated WF5 container")
    return out


def primary_pairs(status):
    groups = {}
    with status.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["analysis_role"] == "PRIMARY_WITHIN_PATIENT" and row["dynamics_summary_success"]:
                groups.setdefault(row["patient_token"], []).append((row["rhythm_class"], row["segment_token"]))
    return [tuple(dict(groups[key])[rhythm] for rhythm in RHYTHMS) for key in sorted(groups)
            if len(groups[key]) == 2 and set(dict(groups[key])) == set(RHYTHMS)]


def metric(payload, token, rhythm):
    if not payload.startswith(SEGMENT_MAGIC):
        raise ValueError("Invalid WF5 segment format")
    position = len(SEGMENT_MAGIC)
    for value in (token, rhythm):
        n, = struct.unpack_from("<H", payload, position)
        position += 2
        if payload[position:position+n].decode() != value:
            raise ValueError("WF5 segment identity mismatch")
        position += n
    beats, dimensions = struct.unpack_from("<II", payload, position)
    position += 8
    expected = position + 8 * (80 + 8 + 7 + beats * dimensions + 5) + 64
    if dimensions != 8 or len(payload) != expected:
        raise ValueError("Unexpected WF5 segment dimensions")
    value, = struct.unpack_from("<d", payload, position + 8 * (80 + 8))
    if not np.isfinite(value):
        raise ValueError("Invalid displacement")
    return value


def summarize(status: Path, original: Path, manifest: Path, expected_manifest_sha256: str):
    if digest(manifest) != expected_manifest_sha256:
        raise ValueError("Execution manifest hash mismatch")
    identities = json.loads(manifest.read_text())["identities"]
    if digest(status) != identities["status_sha256"] or digest(original) != identities["original_sha256"]:
        raise ValueError("Frozen WF5 input hash mismatch")
    pairs = primary_pairs(status)
    rhythms = {token: rhythm for pair in pairs for token, rhythm in zip(pair, RHYTHMS, strict=True)}
    if not pairs or len(rhythms) != 2 * len(pairs):
        raise ValueError("Empty or duplicate paired segment support")
    scalars = {}
    seen = set()
    size = original.stat().st_size
    with original.open("rb") as stream:
        if read_exact(stream, len(COMBINED_MAGIC)) != COMBINED_MAGIC:
            raise ValueError("Invalid WF5 combined format")
        while stream.tell() < size:
            n, = struct.unpack("<H", read_exact(stream, 2))
            key = read_exact(stream, n).decode()
            length, = struct.unpack("<Q", read_exact(stream, 8))
            end = stream.tell() + length
            if end > size or key in seen:
                raise ValueError("Invalid WF5 payload bounds or duplicate token")
            seen.add(key)
            if key in rhythms:
                scalars[key] = metric(read_exact(stream, length), key, rhythms[key])
            else:
                stream.seek(end)
    if scalars.keys() != rhythms.keys():
        raise ValueError("WF5 container is missing paired dynamics")
    differences = np.asarray([scalars[af] - scalars[sinus] for af, sinus in pairs])
    return paired_stats(differences, 2026092002, 2000)
