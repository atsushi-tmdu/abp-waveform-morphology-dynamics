# Figure and table commands

Run from the repository root with the README environment. Set `CONTROL` to an authorized input directory and create an output directory before running any command.

```sh
mkdir -p output
```

Names under `$CONTROL` are placement names. Request the corresponding frozen input from the authors or use the authorized study archive. The [input schemas](PREPARED_INPUTS.md) explain how to prepare the files. Commands that operate on a saved aggregate produce a numerical extract or verification plot. The reproducibility table identifies panels whose exact published assembly is held separately.

## WF-P and cohort flow

Figure 1a,c uses the tagged covariances included in this repository. Figure 2 derives the historical basis from its protected WF-P catalogue. The discovery script checks the frozen source hashes. The cohort command summarizes prepared rosters for ED Figure 1.

```sh
python check_and_render.py --output output
python upstream/wfp_validation1000_discovery.py --project-root "$CONTROL/wfp_project" --input "$CONTROL/wfp_catalogue" --spec upstream/WFP_DISCOVERY_FROZEN_SPEC.json --out "$CONTROL/wfp_out"
python -m qspace cohorts --input "$CONTROL/rosters.json" --output output/cohorts.json
python -m qspace reconstruction --input "$CONTROL/representatives.npy" --output output/reconstruction.json
```

Place the unchanged `upstream/wp2_run1_development50.py` in `$CONTROL/wfp_project/code/` before a protected discovery replay. Figures 1b and 3a,b have display-only archived sources. The final display commands for those panels were not established. For Figure 4a use the first eligible 60-second, normalized 64-point representatives on the frozen VitalDB support.

## Temporal analysis

Obtain and verify [Supplementary Data 1](FIXED_PARAMETERS.md). The prepared trajectory command calculates observed excursion, MSD and persistence and runs fixed RW/OU predictive filters. Its optional diagnostic RW paths use a caller-supplied stream. The archived R0 and OU commands use the original saved products.

```sh
python -m qspace verify-parameters --input "$CONTROL/FIXED_PARAMETERS_V0_31.json" --output output/parameter_receipt.json
python -m qspace temporal --input "$CONTROL/trajectory.npz" --parameters "$CONTROL/FIXED_PARAMETERS_V0_31.json" --output output/trajectory.json
python -m qspace r0-archive --input "$CONTROL/MSD_SCALING_AGGREGATE_V0_3.json" --output output/r0.json --plot output/r0.png
python -m qspace ou-archive --input "$CONTROL/AGGREGATE_RESULTS_V0_1.json" --output output/ou.json
python -m qspace o3 --input "$CONTROL/accepted_beat_q.npy" --parameters "$CONTROL/count_law.json" --output output/o3.json
```

For Figs. 3c and 4b and ED Table 4 use the correct prepared prefix per endpoint. The template provides per-trajectory estimates. Original cohort bootstrap and eligibility scope are separate historical steps. R0 production simulations were written by `analyze_msd_scaling_v0_3.py`; the portable command extracts the saved aligned lags from that output. `run_archive_only_ou_validation_v0_1.py` summarizes fixed-predictive scores. Development diffusion/time-constant fitting is upstream of that stage. `rw_paths.py` is the audit of plotted archived values, separate from both fitting and simulation. These three original sources remain in the authors' archive.

## Rhythm

See [the frozen Figure 5b replay record](AF_PRIMARY_REPLAY.md). The sealed command checks the execution manifest and its exact original/status digests. The input files can be copied into an authorized data area under the names below. The frozen manifest digest identifies the authenticated original execution manifest. The command generates the primary estimates from that sealed stage. Separately, the edge command generates them from the prepared adjacent edge arrays.

```sh
python -m qspace af-sealed --input "$CONTROL/AF_SINUS_FULL_PRODUCTION_SEGMENT_STATUS_V0_1.jsonl" --container "$CONTROL/combined_scientific_output.sealed" --manifest "$CONTROL/AF_SINUS_SCIENTIFIC_UNSEAL_EXECUTION_MANIFEST_V0_1.json" --manifest-sha256 b5fee1bcc38713c19013172edce220ed22a0197231742fb9be5c3487a9090d5c --output output/af_sealed.json
python -m qspace af --input "$CONTROL/paired_waveform_edges.npz" --form waveform --output output/af_edges.json
python -m qspace rr --input "$CONTROL/linked_edges.npz" --rr-changes "$CONTROL/rr_changes.npz" --rr-slopes "$CONTROL/rr_slopes.npy" --output output/rr.json
python -m qspace phase --input "$CONTROL/phase_edges.npz" --phase-intervals --output output/observed_phase.json
python -m qspace phase --input "$CONTROL/phase_edges.npz" --predicted "$CONTROL/phase_predictions.npz" --phase-intervals --output output/residual_phase.json
```

Use the separately approved patient ordering and supports of the RR and phase analyses. The phase band code applies the historical estimator to the supplied paired support. It does not fit outer-fold waveform RR maps or recover masked density inputs. Figure 5a,c and Supplementary Fig. 1 need the archived density and mask data. Supp. Note 5 requires held-out region fits. Supplementary Tables 1 and 2 have archived aggregate sources. Column selection is limited to the approved disclosure columns.

```sh
python -m qspace aggregate-table --input "$CONTROL/ANGULAR_MOMENT_CONTRAST_AGGREGATE.tsv" --columns scope endpoint estimate ci_low ci_high global_p holm_p --output output/angular_saved.json
python -m qspace aggregate-table --input "$CONTROL/DISTRIBUTION_OVERLAP_AGGREGATE.tsv" --columns scope geometry OVL ci_low ci_high --output output/overlap_saved.json
```

## Interventions and lactate

SM9 selection starts from the final WF6 verified radial event windows. Run once per therapy and per support. The complete-window and ALL_EVENT POST_10_15 denominators differ. Report the relevant component for each input support. The lactate nested command starts after frozen eligibility, time bins and clinical-distance preparation. Run it separately per approved analysis axis.

```sh
python -m qspace intervention --input "$CONTROL/norepinephrine_complete_events.npz" --therapy norepinephrine --output output/ne_trajectory.json --plot output/ne_trajectory.png
python -m qspace intervention --input "$CONTROL/norepinephrine_post_events.npz" --therapy norepinephrine --output output/ne_post.json
python -m qspace intervention --input "$CONTROL/crystalloid_complete_events.npz" --therapy crystalloid --output output/crystalloid_trajectory.json --plot output/crystalloid_trajectory.png
python -m qspace intervention --input "$CONTROL/crystalloid_post_events.npz" --therapy crystalloid --output output/crystalloid_post.json
python -m qspace lactate-nested --input "$CONTROL/wf12_prepared_axis.npz" --output output/lactate_nested.json
python -m qspace lactate --input "$CONTROL/production_results.json" --output output/lactate_saved.json
```

The nested NPZ keys are `m0`, `m1`, `admissions`, `patients`, and `clinical_distance`. Supply both model feature matrices on the same admissions, with unique admission labels and stable patient labels stored as non-object arrays. Clinical distances are the frozen symmetric admission-by-admission distances. Use the frozen labels to reproduce hash-grouped folds. The output contains concordances, difference, percentile interval and per-fold ridge selections. The original WF12 implementation also produced other metrics outside this entry point. Chart linkage and the full clinical rerun remain outside this package's verification.

## Clinical descriptors and sensitivity

Use only the authors' approved aggregate tables. Extract columns with exact header labels.

```sh
python -m qspace aggregate-table --input "$CONTROL/TABLE1_MAIN_BASELINE_CANDIDATE_V1_0.tsv" --columns Characteristic 'MIMIC Development (full N=400; linked n=367)' 'MIMIC Validation (full N=600; linked n=552)' 'VitalDB selected (N=400)' --output output/table1.json
python -m qspace aggregate-table --input "$CONTROL/B8_978_CLINICAL_DESCRIPTORS_AGGREGATE_V0_1.tsv" --columns variable eligible_N observed_N summary --output output/edtable1.json
python -m qspace aggregate-table --input "$CONTROL/AF42_CLINICAL_DESCRIPTORS_AGGREGATE_V0_1.tsv" --columns label scope summary status --output output/edtable2.json
python -m qspace resampling --input "$CONTROL/native_beat.npy" --output output/resampling.json
python -m qspace spectrum --input "$CONTROL/waveforms.npy" --output output/spectrum.json
python -m qspace sphere --input "$CONTROL/development.json" --parameters "$CONTROL/FIXED_PARAMETERS_V0_31.json" --output output/sphere.json
```

The descriptor command starts from approved aggregate cells, preserving disclosure suppression. Original Table 1 clinical linkage and ED Table 1/2 extraction use protected chart and admission joins. The resampling command checks shared native support on one beat. The full 978-patient historical Table 3a reaggregation is recorded in the author review. ED Table 3c/d and ED Table 5 retain separate historical sources. The spherical gate command follows the original Development matching only.
