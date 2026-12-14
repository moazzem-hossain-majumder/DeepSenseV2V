# Delayed beam selection, revision 6

The [protocol](../../paper/MECHANISM_V6.md) was committed as fece742 before this round of fitting. Earlier development results motivated these tests. No new calibration or test scoring took place. No inference here establishes performance on independent drives.

## What was selected

[Training](train_summary.csv) uses 46,720 out-of-scenario predictions per policy and seed. Exchange 64 (full64) led the score and coverage, while wide_power minimized mean loss. [The recorded choice](choice.json) binds the training table by SHA-256. On the [14,240 development targets](val_summary.csv), gate100 led coverage and score, gate25 minimized deficit and wide_hit had the fewest severe misses under equal-scenario weighting. Preserve the distinction between training choice and retrospective leaders.

Seed 0 denotes deterministic policies. Seeds 218, 42 and 7 share observations. Average seeds, weight blocks within each scenario by count, then give each scenario equal weight. Score is percentage within 3 dB minus twice the uncapped mean deficit in dB. [Intervals](val_intervals.csv) pair 4,000 block resamples within scenario. Simultaneous ranges use the 95th percentile of the maximum centered absolute deviation against gps64 and full64 over 48 policies separately for each metric. [Extra paired contrasts](paired.csv) are marginal. [Omissions](influence.csv) recompute the development average after removing each block or scenario with models fixed. The block identifier is local to its scenario.

## Six reviewer questions

1. [Motion](../../src/motion_v6.py) uses a fixed 2.4 s projection. raw_ indicates five nearest directions, cv the final segment, ls least squares, accel quadratic acceleration, turn constant turn, kalman constant velocity filtering and long the refitted exchange after cv. The four other learned menus use the same motion-shift options and shared context as cv with ordering-specific grid residual and disagreement. These settings are diagnostic controls.
2. [Hindsight limits](limits.csv) scan every beam, since the best five can include the strongest eligible beam. These unattainable optima do not enter selection. inside_ masks the corresponding direct prediction to the original 64-beam pool.
3. [Scenario strata](strata.csv) and [block strata](strata_blocks.csv) use the final range in meters (20 and 50), receiver mean segment speed in m/s (3 and 15), absolute wrapped heading difference in degrees (5 and 20), zero-based winning panel, change from the preceding measured sweep and original exclusion. Bins start at zero and include the lower cutoff. Motion estimates are GPS proxies. Sweep diagnostics are never features. Repeated positions give an undefined physical heading even though the numerical angle routine returns a value. After reviewing the marginals, we checked [joint conditions](val_overlap.csv) and a [3 by 3 sensitivity grid](val_grid.csv) on both partitions. Strict inequalities define membership. These post hoc summaries pool windows, unlike the main score. Counts are per seed in the raw files. Divide sums by three for mean event counts and normalize saved_db by n for mean savings. No policy uses these retrospective splits.
4. [Influence](influence.csv) includes all 15 deletions for every policy. No deletion affects training or the reported full estimates.
5. [Full-input prediction](../../src/predict_v6.py) uses 26 standardized features including cross-fitted list offsets. wide_ is a leaf-profile forest and net_ a two-head neural predictor. The corresponding restricted names are inside_ and inside_net_. The forest uses joint profile utilities whereas the neural network ranks marginal predictions.
6. gate0, gate25, selective, gate75 and gate100 use paired half-sample thresholds of 0, 0.25, 0.50, 0.75 and 1 dB. check0 and check1 separate proposal and verification neighbors. The score margin uses a paired difference and a heuristic standard error. Dependence among neighbors precludes a confidence guarantee.

In block tables, changed means an ordered-list difference. Damage comparisons use GPS 64 for direct and motion controls, cv for long, and full64 for gate and check variants. Exclusions and recoveries use the original geometric 64 unless the policy is cv, raw_cv or long, which use the projected pool. Earlier rows retain [their original definitions](../selection_v5/README.md).

## Verify

Run from the repository root with Python 3.11 and requirements-ci.txt.

```sh
python paper/internal_review/mechanism.py
python -m pytest -q -m public_evidence tests/test_mechanism_v6.py
```

These checks replay the public blocks, selections, intervals, limits, scenario omissions and subgroup counts without private weights. [Training code](../../src/motion_v6.py), [scoring](../../src/score_v6.py) and [overlap checks](../../src/regimes_v6.py) use the same Python and RTX 4060 environment as v5. For a raw rebuild follow [v5](../selection_v5/README.md) first, then run python -m src.rebuild_v6. It writes to .project-local/rebuild_v6. The actual run reused the verified v5 local artifacts and ran the four v6 modules individually. The full raw rebuild wrapper was not repeated. The released SHA-256 receipts describe the original private files. Training and serialization can vary across systems.
