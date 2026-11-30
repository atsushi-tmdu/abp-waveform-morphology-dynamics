"""Run a Q-space RC2 analysis on explicitly supplied inputs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import af_sealed, lactate, parameters, prepared, rhythm, sphere, temporal
from . import archive as saved_aggregate

INTERFACE = Path(__file__).resolve().parent.parent / "interface"


def json_read(path):
    return json.loads(path.read_text())


def coordinates():
    basis = pd.read_csv(INTERFACE / "frozen_B8_basis_64x8.csv", float_precision="round_trip").to_numpy()[:, 1:]
    center = pd.read_csv(INTERFACE / "population_center_64.csv", float_precision="round_trip").to_numpy()[:, 1]
    return basis, center


def trajectory(path):
    with np.load(path, allow_pickle=False) as arrays:
        times, q, errors = (arrays[name] for name in ("times", "q", "errors"))
    if (times.ndim != 1 or len(times) < 2 or not np.issubdtype(times.dtype, np.integer)
            or np.any(np.diff(times) <= 0) or q.shape != (len(times), 8)
            or errors.shape != (len(times), 8, 8) or not np.isfinite(q).all()
            or not np.isfinite(errors).all() or not np.allclose(errors, errors.transpose(0, 2, 1))
            or np.any(np.linalg.eigvalsh(errors) <= 0)):
        raise ValueError("Invalid physical-minute Q/O3 trajectory")
    return times, q, errors


def chart(component, result, output):
    fig, ax = plt.subplots(layout="constrained", figsize=(5, 3))
    if component == "temporal":
        for name in ("observed_msd", "reference_msd"):
            if name in result:
                ax.plot(temporal.LAGS, result[name], "o-", label=name)
        ax.set(xlabel="Physical lag (min)", ylabel="Corrected weighted MSD")
        if ax.lines:
            ax.legend()
    elif component == "phase":
        for name in ("af", "sinus", "contrast"):
            ax.plot(np.arange(64) / 64, result[name], label=name)
        ax.legend()
        ax.set(xlabel="Normalized phase", ylabel="Normalized RMS")
    elif component == "r0-archive":
        for name, series in result.items():
            ax.plot(series["lags"], series["observed"], label=name)
            ax.plot(series["lags"], series["rw"], "--", label=f"{name} R0")
        ax.set(xlabel="Physical lag (min)", ylabel="Corrected weighted MSD")
        ax.legend()
    else:
        ax.plot(np.arange(-15, 30), result["trajectory"])
        ax.set(xlabel="Minutes relative to event", ylabel="Median coordinate change")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", choices=("cohorts", "reconstruction", "temporal", "af",
                        "rr", "phase", "intervention", "lactate", "resampling", "sphere", "o3", "spectrum", "lactate-fold", "verify-parameters", "af-sealed", "lactate-nested",
                        "r0-archive", "ou-archive", "aggregate-table"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--parameters", type=Path)
    parser.add_argument("--predicted", type=Path)
    parser.add_argument("--rr-changes", type=Path)
    parser.add_argument("--rr-slopes", type=Path)
    parser.add_argument("--form", choices=("q", "waveform"), default="q")
    parser.add_argument("--reference-paths", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--therapy", choices=("norepinephrine", "crystalloid"))
    parser.add_argument("--ridge", type=float)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--container", type=Path)
    parser.add_argument("--columns", nargs="+")
    parser.add_argument("--phase-intervals", action="store_true")
    args = parser.parse_args()
    name = args.component
    basis, center = coordinates()
    if args.reference_paths < 0:
        parser.error("reference paths must be nonnegative")
    if args.plot and name not in ("phase", "temporal", "intervention", "r0-archive"):
        parser.error("plot is available for phase, temporal, intervention and r0-archive")
    if name == "cohorts":
        result = prepared.cohorts(json_read(args.input))
    elif name == "reconstruction":
        result = prepared.reconstruction(np.load(args.input, allow_pickle=False), basis, center)
    elif name in ("temporal", "sphere"):
        if args.parameters is None:
            parser.error("this analysis requires --parameters")
        fixed = json_read(args.parameters)
        weight = np.asarray(fixed["W_Q8"]["matrix"])
        if name == "sphere":
            files = json_read(args.input)
            result = sphere.calibrate((trajectory(args.input.parent / file) for file in files), basis, center, weight)
        else:
            result = temporal.summarize(*trajectory(args.input), weight,
                            np.asarray(fixed["RW_q_D"]["values"]), np.asarray(fixed["OU_q_OU"]["values"]),
                            fixed["OU_tau"]["values"][0], args.reference_paths, np.random.default_rng(args.seed))
    elif name == "af-sealed":
        if not (args.container and args.manifest and args.manifest_sha256):
            parser.error("af-sealed requires --container, --manifest and --manifest-sha256")
        result = af_sealed.summarize(args.input, args.container, args.manifest, args.manifest_sha256)
    elif name in ("af", "rr", "phase"):
        with np.load(args.input, allow_pickle=False) as archive:
            if name == "phase":
                pairs = rhythm.edge_pairs(archive, np.eye(64))
            else:
                pairs = rhythm.edge_pairs(archive, basis if args.form == "waveform" else None)
        if name == "af":
            result = rhythm.displacement(pairs, 2026092002, 2000)
        elif name == "rr":
            if args.predicted and not (args.rr_changes or args.rr_slopes):
                with np.load(args.predicted, allow_pickle=False) as archive:
                    predictions = rhythm.edge_pairs(archive)
            elif not args.predicted and args.rr_changes and args.rr_slopes:
                with np.load(args.rr_changes, allow_pickle=False) as archive:
                    changes = rhythm.edge_pairs(archive, np.eye(2))
                predictions = rhythm.crossfit_rr(changes, np.load(args.rr_slopes, allow_pickle=False))
            else:
                parser.error("rr requires --predicted or both --rr-changes and --rr-slopes")
            result = rhythm.rr_scalar(pairs, predictions)
        else:
            if args.predicted:
                with np.load(args.predicted, allow_pickle=False) as archive:
                    predictions = rhythm.edge_pairs(archive)
                for patient, estimate in zip(pairs, predictions, strict=True):
                    if any(len(wave) != len(pred) for wave, pred in zip(patient, estimate, strict=True)):
                        raise ValueError("Waveform and RR predictions require identical edge support")
                pairs = [[wave - pred @ basis.T for wave, pred in zip(patient, estimate, strict=True)]
                         for patient, estimate in zip(pairs, predictions, strict=True)]
            result = rhythm.phase_rms(pairs)
            if args.phase_intervals:
                result.update(rhythm.phase_intervals(pairs))
    elif name == "intervention":
        with np.load(args.input, allow_pickle=False) as archive:
            result = prepared.interventions(archive["patient"], archive["q"], args.therapy)
    elif name == "lactate":
        result = prepared.lactate_saved(json_read(args.input))
    elif name == "lactate-fold":
        if args.ridge is None:
            parser.error("lactate-fold requires the preselected --ridge penalty")
        fields = ("train", "train_patients", "train_distances", "test", "test_patients", "test_distances")
        with np.load(args.input, allow_pickle=False) as archive:
            result = lactate.fit_fold(*(archive[key] for key in fields), args.ridge)
    elif name == "lactate-nested":
        with np.load(args.input, allow_pickle=False) as data:
            result = lactate.nested(*(data[key] for key in ("m0", "m1", "admissions", "patients", "clinical_distance")))
    elif name == "r0-archive":
        result = saved_aggregate.r0_curves(json_read(args.input))
    elif name == "ou-archive":
        result = saved_aggregate.predictive_summary(json_read(args.input))
    elif name == "aggregate-table":
        if not args.columns:
            parser.error("aggregate-table requires explicit approved --columns")
        result = saved_aggregate.reviewed_table(args.input, args.columns)
    elif name == "verify-parameters":
        result = parameters.verify(args.input)
    elif name == "o3":
        if not args.parameters:
            parser.error("o3 requires --parameters containing count_law")
        result = {"base_covariance": temporal.o3_base(
            np.load(args.input, allow_pickle=False), json_read(args.parameters)["count_law"]).tolist()}
    elif name == "spectrum":
        result = prepared.covariance_representation(np.load(args.input, allow_pickle=False))
    else:
        samples = np.load(args.input, allow_pickle=False)
        result = {str(grid): prepared.round_trip(samples, grid) for grid in prepared.PHASE_GRIDS}
    if name == "temporal":
        result = {key: None if isinstance(value, float) and not np.isfinite(value) else value
                  for key, value in result.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    if args.plot:
        chart(name, result, args.plot)


if __name__ == "__main__":
    main()
