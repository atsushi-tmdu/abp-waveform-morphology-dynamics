"""Check the tagged WF-P interface and redraw the covariance panels."""
import argparse
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from upstream.wp2_run1_development50 import self_test


def checked_inputs(directory):
    arrays = {}
    manifest = Path(__file__).with_name("INPUT_SHA256.txt")
    for line in manifest.read_text().splitlines():
        digest, name = line.split()
        path = directory / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {name}")
        arrays[name] = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)[:, 1:]
    return arrays


def render(arrays, output):
    basis = arrays["frozen_B8_basis_64x8.csv"]
    center = arrays["population_center_64.csv"][:, 0]
    np.testing.assert_allclose(basis.T @ basis, np.eye(8), atol=1e-12, rtol=0)
    np.testing.assert_allclose(basis.mean(axis=0), 0, atol=1e-12, rtol=0)
    prototype = center + basis @ np.arange(8)
    np.testing.assert_allclose(basis.T @ (prototype - center), np.arange(8), atol=1e-12)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), layout="constrained")
    for ax, label, name in zip(
        axes[:2], ("Within patient", "Between patients"),
        ("Sigma_W_short_window_64x64.csv", "Sigma_B_ordinary_64x64.csv"), strict=True
    ):
        covariance = arrays[name]
        np.testing.assert_allclose(covariance, covariance.T, atol=1e-12, rtol=0)
        scales = np.sqrt(covariance.diagonal())
        correlation = covariance / np.outer(scales, scales)
        image = ax.imshow(correlation, vmin=-1, vmax=1, cmap="RdBu_r", extent=(0, 1, 1, 0))
        ax.set(title=label, xlabel="Normalized phase", ylabel="Normalized phase")
    fig.colorbar(image, ax=axes[:2], label="Correlation", shrink=0.8)
    eigenvalues = np.linalg.eigvalsh(arrays["Sigma_B_ordinary_64x64.csv"])[::-1]
    axes[2].plot(np.arange(1, 65), eigenvalues, color="black")
    axes[2].set(xlabel="Component", ylabel="Eigenvalue", title="Between patients")
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "figure1_covariance_checks.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", type=Path, default=Path(__file__).with_name("interface"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    arrays = checked_inputs(args.interface)
    self_test()
    render(arrays, args.output)


if __name__ == "__main__":
    main()
