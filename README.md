# Q-space V0.44 local software release candidate

This candidate covers arterial pulse preprocessing primitives, the frozen WF-P coordinate interface, and verification plots of the covariance and spectrum in Figure 1. The companion V0.44 audit identifies additional analysis and renderer sources for the authors.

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

The upstream MIT code notice and ODbL data notice are in `upstream/`. The authors must confirm licensing for the new wrapper and repository documentation and approve release metadata before publishing.
