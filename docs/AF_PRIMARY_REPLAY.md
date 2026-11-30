# Figure 5b primary AF comparison

The verified WF5 implementation is `src/run_wf5_af_sinus_scientific_unseal_v0_1.py` at commit `277aedf402508f512132e6ee3c10ceedd6785a52` (file SHA-256 `07827e61846850434fac358e0797b2cb394dae6afd2bf5ffd473be8a7815d15b`). This identifies the implementation used for verification in the authors’ controlled environment. The portable `af` command in this package starts from eligible paired edges.

The frozen upstream waveform processing was run on 208 recordings from 104 candidate patients. The accepted and rejected beat identities and the sealed outputs matched for all 84 selected recordings from 42 patients. The edge reference was independently reconstructed from the frozen rules and checked against 252 archived waveform-difference arrays. All 57,119 within-block beat pairs and their order matched, with zero additions or omissions.

The WF5 runner selected pairs from frozen status records and aggregated sealed summaries. In the separate comparison manifest, the runner hash was updated to the verified version after the frozen inputs and 11 original outputs were authenticated. The historical manifest was retained. The median paired difference was 1.070751885389108 coordinate units (95% CI 0.29122059933161293 to 2.091774598514209). The estimate and interval agreed with the frozen output within 1e-12. This upstream verification covers the primary comparison. The 39-patient RR-linked analysis has separate inputs and verification.

See [prepared input schemas](PREPARED_INPUTS.md) for the portable calculations and [the reproducibility table](REPRODUCIBILITY.tsv) for other panels.

Run the [sealed-stage command](FIGURE_COMMANDS.md#rhythm) with the authenticated status ledger, original combined container and historical execution manifest. The portable reader authenticates those input bytes and reports only the primary aggregate. The authors' verification executed the surviving WF5 runner separately, then regenerated and compared the upstream waveforms and eligible edges. The portable reader does not invoke those waveform stages.
