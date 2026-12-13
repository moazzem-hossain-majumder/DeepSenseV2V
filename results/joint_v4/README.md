# Joint replacement and GPS timing sensitivity

[Manuscript](../../paper/deliverables/current/DeepSense-V2V.pdf) · [Design and subsequent extension](../../paper/JOINT_RISK_V4.md) · [Public block records](blocks.csv) · [Paired estimates](contrasts.csv) · [Policy frontiers](frontier.csv)

F14 (power-aware exchange, PAE) remains the primary frozen model. All new decisions use only the training partitions of three other scenarios and are scored on previously explored development windows. No new calibration or test predictions. Only the existing public review v3 aggregates are used for the separate preference analysis. These are descriptive, post hoc comparisons.

## Power and coverage

On 14,240 matched development targets the archived policy averaged 91.03% within 3 dB and 1.804 dB mean loss. Exact joint search with zero extra local misses gave 90.62% and 1.349 dB. Relative to the archive, loss fell 0.454 dB (paired 95% block range for reduction 0.139 to 0.717), and coverage changed by −0.419 points (−1.679 to +0.347). A range spanning zero does not establish noninferiority. Severe misses fell from 4.62% to 3.51%, with a paired range spanning zero for the change. The policy modified 99.51% of lists. It is an active second search, with extra computational cost outside the compiled F14 latency benchmark.

Single swaps at the same budget gave 1.454 dB. The paired difference for joint minus single was −0.105 dB (−0.128 to −0.056). The approximate two-beam procedure achieved 1.366 dB. Exact joint scoring versus that approximation gave −0.017 dB (−0.065 to +0.034). These contrasts support a benefit from a larger action set. They do not establish a unique accuracy benefit from exact accounting.

The joint procedure predicted a local coverage gain of 5.33 points yet lost coverage in two of four scenarios. The zero budget constrains net neighbor counts. It allows the identities of successful neighbors to change. The separate-cost approximation breached one or both actual local limits on 0.50% of decisions. All exact constrained choices satisfied their empirical count constraints. Neither method guarantees reliability on a new trajectory.

## Reading the tables

- Each block row identifies scenario, recording block, input lag, method and seed. Seed 0 denotes a deterministic rule for reporting. Nominal trajectory training uses fixed random state 218. The archive uses seeds 218, 42 and 7. The diagnostic architecture refits use seed 218. Average those seeds before drawing recording blocks. Each rate is in percent. APL is the mean uncapped deficit in dB. Severe means strictly over 10 dB.
- The initial lists are base (new trajectory fit), f14 (archived policy) and refit (new PAE fit with common scoring). With lag 19, f14 is the earlier archived list without retraining. nominal_stale is the nominal trajectory fit applied to older histories. No exchange is applied to that special control. Its changed column is relative to the nominal trajectory list.
- Prefixes f14_ and refit_ denote a second search from those lists. With neither prefix the search starts from base. Single uses the first 51 actions. Joint and factor have all 501. The factor method approximates each criterion by the union with the additions plus the sum of single removal changes. The measured local statistics always use the actual final set. Suffixes 0, 1, 3, 6 and 12 bound the extra local 3 dB misses among 128 neighbors and prohibit a net increase above 10 dB. Free minimizes uncapped loss without count constraints. Max prioritizes 3 dB successes with loss as tie breaker.
- The local columns are changes from the respective starting list on source profiles. Violations are percentages of decisions violating the count constraints on those profiles. Undefined local quantities are blank. The d_ columns in contrasts.csv subtract the specified ref at ref_lag from the named policy at lag. Each row averages observations within scenario then scenarios equally. Low and high are paired stratified block bootstrap percentiles with 4,000 draws and seed 218. The small number of recording blocks and the number of contrasts limit inference. No multiplicity correction.
- frontier.csv separates development from the older post hoc test results and marks points for which no other listed policy has both at least as much coverage and at most as much loss with one strict improvement. Test uses all previously scored review v3 alternatives. Development groups by lag and excludes nominal_stale. The manuscript's development figure restricts the curve to the archived policy and its extensions. No interpolation, fitted operating point or formal confidence region is implied.

## Interpreting the previously opened test results

[Switching weights](switch.csv) subtract the power forest from F14 in each scenario. [Utility sensitivity](utility.csv) computes the paired contrast in coverage points minus a specified weight times mean loss. The weight 2 matches the original inner selection objective. The empirical preference changes near 5.67 points per dB overall, but near 2.34 in Scenarios 37 and 39 and 32.30 in Scenario 38. Ratios are unstable near zero loss differences. The switch is descriptive. The price of a dB depends on the application.

## Timing and reconstruction

Eight one-seed architecture refits on the same 14,240 development targets yielded 90.84% coverage and 1.890 dB deficit at nominal age, versus 86.24% and 2.329 dB at lag 19. The delayed trajectory reference reached 80.20% and 5.025 dB. The exchange improvement over that reference was 6.04 points [0.98, 8.84]. Scenario 39 alone contributed about 4.84 of those 6.04 macro points. Reusing the nominal trajectory fit on older queries reached 81.49%, above the delayed refit's 80.20%. Refitting does not by itself compensate for older observations.

The lagged refit with joint zero-budget search reached 85.11% and 1.882 dB. Relative to the lagged refit alone, changes were −1.13 points [−3.73, +0.44] and −0.446 dB [−0.750, −0.005]. Relative to the approximate score, the joint search lost 0.55 points [−1.18, −0.07] with a 0.002 dB increase in loss. We do not promote this extension. No model in this study resolves the upstream GPS clock uncertainty.

The design uses positions 28 to 187 in each sequence of 187. Both a nine-sample history at the nominal cutoff and an equally long history ending 19 rows earlier fit within the sequence. Verify position columns and GPS and RF filename timestamps against local raw CSVs. The recorded margin is the earlier of the CSV target time and all target power filename times, minus 500 ms, minus the latest GPS filename time of either vehicle in that history, in seconds. For the lagged fit the minimum across training and evaluation is over 1.20 s. This is a conditional sensitivity analysis using the reported sub-second interpolation span. Timestamp accuracy, reception delays and underlying GPS endpoint identities cannot be established. The fixed age shift also changes the difficulty of predicting the same target. It is not an estimate of the isolated effect of interpolation.

Fit the offset and five-rank default on the matching source subset, train the 28-option trajectory regressor and use 128 nearest histories in the existing seven-dimensional standardized feature space. For the common-setting refit, cross-fit each training scenario on its two source peers before constructing the exchange targets, re-mine anchors, and refit both binary and power estimators. No source selection uses development scores. All decision hashes are local integrity receipts. They are not timestamps of independent registration.

## Commands

Use Python 3.11 with the existing project dependencies, CUDA and trusted local training and development shards, scenario CSVs and frozen F14 development choices. Use a fresh repository-local working copy for regeneration. Completed fold receipts require their local cache, which is excluded from Git. Keep published files intact and start with empty results/joint_v4 and data/processed/joint_v4 directories for a new run.

```sh
python -m src.joint_risk_v4
python -m src.refit_joint_v4
python -m src.joint_score_v4
python paper/internal_review/frontier.py
python -m pytest -q tests/test_joint_v4.py
```

The last two steps can use public results alone with the public_evidence test marker. The separate public calculation reconstructs paired contrasts from block records. The tests also check all 501 actions against a brute-force example, local feasibility, menu uniqueness and CPU versus GPU choices. These checks are internal and do not amount to replication by a different laboratory.
