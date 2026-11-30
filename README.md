# Q-space V0.44 local final software candidate

This candidate includes the frozen WF-P coordinate interface, tagged preprocessing and discovery code, aggregate Figure 1 checks, and prepared-input downstream analysis commands. The reproducibility table and companion author audit describe the tested stage and remaining source gaps.

| Manuscript location | Entry point and coverage |
|---|---|
| Figure 1a and 1c | `check_and_render.py` builds verification plots from the tagged cohort covariance matrices. |
| Figure 1b and Figures 2–5 | The frozen B8 decoder and centre support the coordinate calculations. See the V0.44 audit for individual displays and remaining release gates. |
| SM1 | `upstream/wp2_run1_development50.py` contains detection, beat resampling and morphology QC primitives. Its synthetic self-test checks implementation invariants. |
| Supplementary Data 2 | `interface/` includes the two byte-identical tagged WF-P files. |

Use Python 3.13.7. Install the listed dependencies in an isolated environment and run these commands in order.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python check_and_render.py --output output
```

The entry point validates the input hashes and basis, runs the upstream synthetic self-test (seed 12345), and writes `output/figure1_covariance_checks.png`. The plots are aggregate numerical checks for the indicated panels. The final manuscript layouts and the cohort-level analyses require the additional sources described in the audit.

The default input location is `interface/`. An independently obtained copy can be supplied with `--interface DIR`. Use the matching files from [WF-P v1.0.0](https://doi.org/10.5281/zenodo.22055195), local tag commit `aea7e0076a7b8ab0fcdf8cc26bb086e34c009138`. Keep filenames and bytes unchanged. The original clinical and waveform records come from MIMIC-III v1.4, the MIMIC-III Waveform Database Matched Subset v1.0 and VitalDB v1.0.0 under their respective access rules. The verified entry point needs only the included aggregate inputs.

The upstream MIT code notice and ODbL data notice are in `upstream/`. The authors must confirm licensing for the new study code and repository documentation and approve release metadata before publishing.

## Downstream commands

Use the same Python environment as above, from the repository root. The recovery scope by manuscript figure, panel, table and method is in [the reproducibility table](docs/REPRODUCIBILITY.tsv). Run the verified public and synthetic checks in order.

```sh
python check_and_render.py --output output
python upstream/wfp_validation1000_discovery.py --self-test
python tests/smoke.py
python -m unittest discover -s tests -p test_round_trip.py
```

Use `python -m qspace --help` for the prepared-input commands. See [input schemas and commands](docs/PREPARED_INPUTS.md) for the controlled workflow and expected outputs. The inputs passed to these commands must be prepared in the authorized environment. The demonstration creates its own synthetic fixtures. Its reference simulations are small and designed to test the code path.

All new downstream commands operate below the acquisition or eligibility stage. Controlled-input verification covered temporal observations, the primary AF estimate and SM12. The author review packet identifies additional historical codes, controlled-file prerequisites and precise remaining gaps.

The tagged WF-P code remains under its upstream MIT notice. The upstream aggregate data notice is in `upstream/DATA_LICENSE.md`. Project-wide licensing and public repository metadata are pending author selection.

## Published sources and primary rhythm verification

[Published source files by manuscript location](docs/PUBLIC_ANALYSIS_CROSSWALK.tsv) gives pinned file links for the upstream waveform processing, population geometry and related earlier work. [Figure 5b verification](docs/AF_PRIMARY_REPLAY.md) identifies the WF5 implementation and the results of replaying the primary patient and beat-pair selection in the controlled environment. The public-facing AF command calculates the primary contrast from prepared edges.

Use [figure and table commands](docs/FIGURE_COMMANDS.md) for copyable invocations, including the primary AF sealed aggregate, archived R0 display checks, nested lactate concordance on prepared data, and clinical-table transcription. The final assembly adds synthetic verification via `python -m unittest discover -s tests`. For protected data, use the archived input manifests and preserve the distinction between starting from original records, prepared inputs and saved aggregates.
