"""Exercise portable commands on freshly generated synthetic inputs."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def main():
    rng = np.random.default_rng(817)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        times = np.arange(120)
        q = rng.normal(size=(120, 8)).cumsum(axis=0)
        errors = np.repeat((np.eye(8) * .05)[None], 120, axis=0)
        np.savez(root / "trajectory.npz", times=times, q=q, errors=errors)
        np.savez(root / "broken.npz", times=times[::-1], q=q, errors=errors)
        np.save(root / "wave.npy", rng.normal(size=(25, 64)))
        np.save(root / "beat.npy", np.sin(np.arange(57) * .12))
        (root / "parameters.json").write_text(json.dumps({
            "W_Q8": {"matrix": np.eye(8).tolist()}, "RW_q_D": {"values": [.8] * 8},
            "OU_q_OU": {"values": [.8] * 8}, "OU_tau": {"values": [24.]},
            "count_law": [-4., -.6],
        }))
        for filename, size in (("edges", 8), ("wave_edges", 64), ("rr_changes", 2), ("rr_predict", 8)):
            np.savez(root / f"{filename}.npz", **{
                f"{i}_{j}_0": rng.normal(size=(40, size)) for i in range(5) for j in range(2)
            })
        np.save(root / "rr_slopes.npy", rng.normal(size=(5, 2, 2, 8)))
        events = rng.normal(size=(24, 45, 8))
        events[0, 0] = np.nan
        np.savez(root / "events.npz", patient=np.arange(24) % 12, q=events)
        (root / "rosters.json").write_text('{"a":[1,2,3],"b":[2,4]}')
        (root / "scores.json").write_text(json.dumps({
            "axes": [{"axis": "synthetic", "admissions": 10, "patients": 9, "C_M0": .5, "C_M1": .54, "Delta_C": .04}],
            "primary": {"bootstrap_ci": [.01, .08]},
        }))

        def run(name, source, *options, succeeds=True):
            output = root / f"{name}.json"
            result = subprocess.run([sys.executable, "-m", "qspace", name, "--input", str(root/source),
                                     "--output", str(output), *options], capture_output=True, text=True)
            if not succeeds:
                assert result.returncode and "Invalid physical-minute" in result.stderr
                return None
            assert result.returncode == 0, result.stderr
            print(name, "PASS", flush=True)
            return json.loads(output.read_text())

        params = ("--parameters", str(root / "parameters.json"))
        assert run("cohorts", "rosters.json")["intersections"]["a"]["b"] == 1
        assert run("reconstruction", "wave.npy")["N"] == 25
        curve = run("temporal", "trajectory.npz", *params, "--reference-paths", "20", "--plot", str(root/"curve.png"))
        assert len(curve["observed_msd"]) == 8 == len(curve["reference_msd"])
        assert (root/"curve.png").stat().st_size > 0
        assert run("af", "edges.npz")["N"] == 5
        assert run("rr", "edges.npz", "--rr-changes", str(root / "rr_changes.npz"),
                   "--rr-slopes", str(root / "rr_slopes.npy"))["residual"]["N"] == 5
        assert len(run("phase", "wave_edges.npz", "--predicted", str(root / "rr_predict.npz"),
                       "--plot", str(root/"phase.png"))["contrast"]) == 64
        event = run("intervention", "events.npz", "--therapy", "norepinephrine",
                    "--plot", str(root/"intervention.png"))
        assert event["trajectory_events"] == 23
        assert np.asarray(event["trajectory_pointwise_ci"]).shape == (2, 45, 8)
        assert np.asarray(event["post_pointwise_ci"]).shape == (2, 8)
        assert run("lactate", "scores.json")["axes"][0]["patients"] == 9
        train, test = rng.normal(size=(14, 4)), rng.normal(size=(8, 4))
        np.savez(root / "fold.npz", train=train, test=test,
                 train_patients=np.arange(14), test_patients=np.arange(14, 22),
                 train_distances=np.abs(train[:, 0, None] - train[None, :, 0]),
                 test_distances=np.abs(test[:, 0, None] - test[None, :, 0]))
        fold = run("lactate-fold", "fold.npz", "--ridge", ".01")
        assert fold["evaluated_patients"] == 8
        assert min(fold["weights"]) >= 0
        assert len(run("resampling", "beat.npy")) == 5
        assert run("spectrum", "wave.npy")["d95"] > 0
        np.save(root / "beat_q.npy", rng.normal(size=(32, 8)))
        assert np.min(np.linalg.eigvalsh(run("o3", "beat_q.npy", *params)["base_covariance"])) > 0
        run("temporal", "broken.npz", *params, succeeds=False)


if __name__ == "__main__":
    main()
