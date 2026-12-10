# Selective two-camera fusion on development validation

Selective fusion scored 84.80253% versus GPS at 84.80456% and always using the fused model at 84.58926%. The paired difference from GPS was −0.00203 percentage points (descriptive 95% block range −0.19503 to +0.13622). Mean deficit was 4.61216 versus 4.59670 dB. Keep GPS as the reference.

The two predictors chose different five-beam sets on 2,925 windows. Only 87 changed success. The gate switched 1,313 times, preserving 26 of 31 potential gains while avoiding 33 of 56 losses. Its net changes were +9, 0, −5 and −1 for Scenarios 36–39. Three more successes overall still yielded a slightly lower macro score because 36 has more windows. Shuffling only the two visual features entering the gate reproduced the macro score. The fused model still saw synchronized images. This control offers no evidence for additional value from those two gate features.

## Where the original RGB model helped and hurt

Among disagreements, low visual change yielded 24 gains and 7 losses, medium 5 and 34, high 2 and 15. Short range yielded 21 and 6, medium 4 and 20, long 6 and 30. These are separate overlapping comparisons, using thresholds fitted on training disagreement windows in each fold. Short-range boundaries varied from 9.93 to 16.25 meters. Low visual change means less change in cached image features. It cannot identify obstruction, lighting or motion as a cause.

The positive low-change balance came from 36 (+11) and 38 (+6). Scenario 39 tied and 37 had no low-change disagreements. In 38 alone the medium and high change groups lost 41 net successes while the short-range group gained five. That scenario accounted for 51 of the 56 total RGB losses. These are exploratory associations, not independent replications or thresholds for retuning.

## Why gating has limited room

Of 2,235 GPS misses, 1,949 had no beam within 3 dB of the global best anywhere in the shared 64 candidates. A different selector restricted to those candidates cannot recover these misses. Of the other 286 misses the current fused model recovered 31. Perfect hindsight switching between these two policies would reach 85.00428% macro, only 0.19972 points above GPS. This diagnostic uses validation labels and cannot be deployed. The oracle row uses GPS on ties and does not optimize deficit.

See [design](../../paper/SELECTIVE_RGB_V1.md), [rates](summary.csv), [blocks](blocks.csv) and [conditions](conditions.csv). Group 0/1/2 means low/middle/high except shared_beams, which is a count. The gate's heading dispersion field measures the original short GPS heading dispersion. Each condition counts the same disagreement population. Do not sum across fields. Calibration and test were reserved. With local temporal RGB inputs, run python -m src.selective_rgb, python -m src.selective_score and python -m unittest discover -s tests -p test_selective_rgb.py. Replay verified scenario rates, five-beam membership, cross-fitting and diagnostic counts.
