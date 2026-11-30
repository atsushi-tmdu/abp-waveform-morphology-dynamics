"""Clean-checkout checks for the final release entry points."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from qspace import af_sealed, lactate


class FinalCommandTest(unittest.TestCase):
    def run_cli(self, component, source, *args):
        output = source.with_name(component + ".json")
        result = subprocess.run([sys.executable, "-m", "qspace", component, "--input", str(source),
                                 "--output", str(output), *map(str, args)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(output.read_text())

    def test_sealed_aggregate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frozen, status, manifest = (root / n for n in ("combined.sealed", "status.jsonl", "manifest.json"))
            rows, data = [], bytearray(af_sealed.COMBINED_MAGIC)
            for patient in ("A", "B", "C"):
                for r, rhythm in enumerate(af_sealed.RHYTHMS):
                    token = f"{patient}-{r}"
                    rows.append(dict(analysis_role="PRIMARY_WITHIN_PATIENT", dynamics_summary_success=True,
                                     patient_token=patient, segment_token=token, rhythm_class=rhythm))
                    def text(value):
                        raw = value.encode()
                        return struct.pack("<H", len(raw)) + raw
                    payload = (af_sealed.SEGMENT_MAGIC + text(token) + text(rhythm) +
                               struct.pack("<II", 0, 8) + bytes(88*8) + struct.pack("<d", 3. - r) +
                               bytes((6+5)*8+64))
                    data.extend(text(token) + struct.pack("<Q", len(payload)) + payload)
            status.write_text("".join(json.dumps(row)+"\n" for row in rows))
            frozen.write_bytes(data)
            manifest.write_text(json.dumps({"identities":{"status_sha256":af_sealed.digest(status),
                                                          "original_sha256":af_sealed.digest(frozen)}}))
            args=("--container", frozen, "--manifest", manifest, "--manifest-sha256", af_sealed.digest(manifest))
            result = self.run_cli("af-sealed", status, *args)
            self.assertEqual(result, {"N":3, "estimate":1., "ci_low":1., "ci_high":1.})
            status.write_text(status.read_text()+"\n")
            with self.assertRaisesRegex(ValueError,"input hash mismatch"):
                af_sealed.summarize(status, frozen, manifest, af_sealed.digest(manifest))

    def test_nested_lactate(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)/"mini.npz"
            n=30
            x=np.linspace(0, 2, n)
            patients=np.array([f"p{i:02}" for i in range(n)])
            np.savez(source, m0=x[:,None],m1=np.column_stack([x,x]),admissions=np.arange(n),patients=patients,
                     clinical_distance=np.abs(x[:,None]-x))
            result=self.run_cli("lactate-nested",source)
            self.assertEqual(result["scored_patients"],n)
            self.assertEqual(result["C_M1"],1.)
            self.assertEqual(result["bootstrap_ci"],[0., 0.])
            self.assertEqual(result["selected_penalties_by_outer_fold"]["M0"],[100.]*5)

    def test_reviewed_table(self):
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/"table.tsv"
            source.write_text("label\tvalue\tignored\nAge\t[50, 75]\tunused\n")
            self.assertEqual(self.run_cli("aggregate-table",source,"--columns","label","value"),
                             {"columns":["label","value"],"rows":[["Age","[50, 75]"]]})


if __name__=="__main__":
    unittest.main()
