# Reviewer response and adversarial audit

[Current manuscript](../../paper/deliverables/current/DeepSense-V2V.pdf) · [Design](../../paper/POSTHOC_V3.md) · [Paired estimates](results.csv) · [Block data](blocks.csv)

All comparisons added here are post hoc. The original study had already opened these test blocks. The frozen inputs, trajectories and F14 checkpoints remain unchanged. Each new candidate list was saved locally before the scoring function ran. The [hash record](decisions.json) is an integrity check. It cannot establish prospective registration or prove that a test was accessed only once. The same limitation applies to the original protocol and scores committed together.

## Findings by reviewer concern

1. **Position timing remains unresolved.** [Timing audit](timing_audit.csv) matches both vehicles' coordinates, HDOP and row times to all four stored partitions by absolute sample ID, including extended histories. On the test split 13,757 of 19,631 histories contain a GPS filename timestamp later than the nominal cutoff. That count is not the number of interpolations. None of the four CSV headers has an explicit interpolation indicator. The [dataset description, III-B](https://arxiv.org/html/2406.17908v1) mentions decimal precision and interpolation over gaps shorter than one second. Altitude or DOP precision above four decimals flags 15,750 test histories, far too ambiguous to classify original fixes. No test history passes both screens. Raw acquisition logs, endpoints and calibration between power and GPS clocks are needed for a causal estimate. Scenario 36 has a uniform −655 ms RF filename offset against the row clock. We use neither clock to claim deployment performance.
2. **Document authority.** The current PDF and its editable package are linked above. The human author template and older drafts serve separate purposes.
3. **Direct alternatives.** Winner count, linear mean power and supervised tree neighborhoods use all three other training scenarios, the seven features from review v2 and the same warm-up. The forest uses 128 draws per query, 64 trees, 64 minimum examples per leaf and three seeds. A CUDA implementation evaluates greedy utilities with double precision. The power forest improves mean loss by 0.450 dB [0.189, 0.647] while losing 2.55 coverage points [1.21, 3.50]. F14 cannot claim the lowest deficit.
4. **Candidate width.** [Pool counts](pools.csv) show that increasing the prefix from 64 to 128 removes 1,040 exclusions. A width of 256 eliminates them all. The direct mean-power width sweep uses the common unrestricted warm-up. Its results do not estimate a retrained exchange model. Width 64 is an inherited design choice.
5. **Ablations.** Removing pairs costs 0.52 points and increases loss by 0.108 dB. Boosted scores alone are close to the full model. The data do not establish a need for the ensemble or the precise penalty. The tree comparisons retain the risk model. Inputs and weights are frozen, so this is a scoring ablation.
6. **Common policy.** With fixed weights and gate parameters across folds the differences are −0.045 points and +0.031 dB. Neither interval excludes zero. Fitted weights, location-specific training data and mined anchors still vary by fold. This is no deployment rule for an unseen city. Generalization claims are confined to these recordings.
7. **Reconstruction.** [Feature specification](../../paper/internal_review/features.tex) describes the 12, 19 and 26 columns. The executable definitions in context_v1, trajectory_v1 and beyond64 determine handling of degenerate motion and rounding.
8. **Efficiency.** [Paired timings](compiled.csv) alternate native and compiled inference on the same 50 windows after five warm-up calls per fold. Numba 0.66.0 packs and traverses numeric trees. Seed 218 agrees exactly with all 15,931 eligible development lists. Median CPU times span 3.11–3.93 ms. Timing includes assembled-history feature computation and decoding. It excludes compilation, I/O, sensing and RF measurement. The compiled code assumes finite inputs and the frozen numerical estimators.
9. **Manuscript.** The main paper uses descriptive names and PAE for F14. It includes a system figure, measurement layout, route categories, feature table, adverse findings and nominal-time caveat. Dhaka appears in a standalone synthetic supplement.
10. **Adversarial decision.** A claim of universal power superiority fails against the power forest. A claim that the fixed pool is necessary fails the width comparison. A strictly causal 500 ms claim lacks endpoint evidence. The defensible result is the empirical split between candidate exclusion and ranking errors and the measured trade-off between coverage and mean deficit. This is a self-audit, without external review or independent drives.

## Reproduction

From the repository root with the original local environment and trusted checkpoints, run the following commands. Keep existing published outputs in a separate checkout if regenerating timings.

```sh
python -m src.gps_provenance
python -m src.posthoc_v3
python -m src.compiled_review
python paper/internal_review/followup.py
python -m pytest -q tests/test_posthoc_v3.py
```

The last two commands can check the public tables without the private data. Use the public_evidence marker to omit GPU and compiler tests. The four scopes are all test rows, ontime (5,874 windows, three scenarios), matched (17,636 nominal decisions) and lag19 (same targets using earlier frozen decisions from the same sequence). The delayed arm includes warm-up decisions and changes input age. It does not remove possible training interpolation. For each scope average observations within scenario then scenarios equally. Delta columns subtract F14. Low and high are marginal percentiles from 4,000 paired scenario-stratified block draws. No multiple-comparison adjustment or independent confirmation is claimed.
