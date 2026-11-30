# Arterial pressure waveform morphology and dynamics

Analysis code for *A shared coordinate system for arterial pressure waveform morphology and dynamics* (manuscript V0.44). A fixed basis maps each normalized arterial pulse to eight coordinates. The analyses use those coordinates to reconstruct pulse contours, follow changes in morphology over time, and compare beat-to-beat displacement during atrial fibrillation and sinus rhythm.

## Run the first example

From the repository root, use Python 3.13.7 and the pinned dependencies.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python check_and_render.py --output output
```

Open `output/figure1_covariance_checks.png`. It shows the within- and between-patient phase correlations and the between-patient eigenspectrum associated with Fig. 1a,c. The command uses the cohort covariance matrices supplied in `interface/`, verifies their hashes and checks the frozen basis. It runs without patient records.

## Find an analysis

| Manuscript result | Starting input | Calculation and instructions |
| --- | --- | --- |
| Fig. 1a,c and Fig. 2. Phase correlations, basis and reconstruction | Included covariance matrices for Fig. 1a,c. Authorized waveform catalogue for basis derivation, or prepared contours for reconstruction | [Waveform processing and reconstruction](docs/FIGURE_COMMANDS.md#wf-p-and-cohort-flow) |
| Figs. 3–4. Temporal displacement and external evaluation | Patient-level coordinate trajectories, observation-error covariances and fixed temporal parameters. Saved aggregates for the archived curves | [Temporal calculations and archive readouts](docs/FIGURE_COMMANDS.md#temporal-analysis) |
| Fig. 5. Paired AF–sinus comparison and waveform variation | Prepared eligible edges, or the frozen status ledger and segment summaries for the primary contrast. The RR-linked analysis requires its own matched inputs | [Rhythm commands](docs/FIGURE_COMMANDS.md#rhythm) and [verification of the primary patient and beat-pair selection](docs/AF_PRIMARY_REPLAY.md) |
| Supplementary Fig. 2 and Supplementary Table 3. Intervention windows and lactate-course ordering | Eligible event windows for intervention summaries. Prepared features, clinical distances and patient grouping for nested lactate evaluation | [Intervention and lactate commands](docs/FIGURE_COMMANDS.md#interventions-and-lactate) |
| Table 1, Extended Data and SM12. Cohorts, clinical summaries and representation checks | Prepared rosters or approved aggregate tables. Native beat samples for interpolation checks, or frozen trajectories and parameters for the spherical reference | [Cohort counts](docs/FIGURE_COMMANDS.md#wf-p-and-cohort-flow) and [clinical descriptors and sensitivity analyses](docs/FIGURE_COMMANDS.md#clinical-descriptors-and-sensitivity) |

The [figure-by-figure reproducibility table](docs/REPRODUCIBILITY.tsv) gives the starting input and verification status for each panel, table or method. It distinguishes calculations checked on frozen study inputs, implementations tested with synthetic inputs, and commands that read previously computed results. Coverage of waveform examples, density panels and final layouts is recorded there.

## Data and parameters

The recordings came from MIMIC-III v1.4, the MIMIC-III Waveform Database Matched Subset v1.0 and VitalDB v1.0.0. Commands using patient-level data run in an authorized environment. Some analyses also require the study's frozen selections or derived inputs. The [input schemas](docs/PREPARED_INPUTS.md) describe their contents and file layout. The [fixed-parameter instructions](docs/FIXED_PARAMETERS.md) give the identity and verification command for the temporal parameters in Supplementary Data 1.

The population centre, eight-coordinate basis and cohort covariance matrices in `interface/` come from WF-P v1.0.0. The [upstream source table](docs/PUBLIC_ANALYSIS_CROSSWALK.tsv) links to the corresponding files at fixed commits.

## Test the implementation

Run these commands from the repository root after the installation above. The tests create their own synthetic inputs.

```sh
python upstream/wfp_validation1000_discovery.py --self-test
python tests/smoke.py
python -m unittest discover -s tests
```

## Citation and licensing

Use the [software citation](CITATION.cff) when citing this repository. The analysis code and documentation written for this study are released under the [MIT License](LICENSE). The upstream WF-P code is distributed under its [MIT license](upstream/LICENSE_CODE.txt). The upstream aggregate numeric files carry the [ODbL 1.0 notice](upstream/DATA_LICENSE.md).
