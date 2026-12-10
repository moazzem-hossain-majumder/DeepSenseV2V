# Beyond K64 development results

The prespecified contextual replacement policy reached 87.62067% versus 84.80456% GPS, a gain of 2.81612 percentage points. Its descriptive paired block range was −0.21973 to +4.59588 points. Mean deficit fell from 4.59670 to 2.66691 dB. Among 16,643 windows it substituted one beam on 9,249 and two on 1,638, always keeping five probes. It gained 476 successes and lost 113. Of 1,949 K64 exclusions, it rescued 475. The all-action hindsight ceiling of 95.45448% uses validation labels and is not deployable.

## Concentration audit

The primary gained 19 and lost 22 in Scenario 36, gained zero and lost 11 in 37, gained 229 and lost 51 in 38, and gained 228 and lost 29 in 39. Blocks 38:14 and 39:8 account for 431 of 475 recovered exclusions. The most powerful selected beam was index 32 on 149 gains in 38 and 33 on 150 gains in 39. Excluding 39 leaves a +1.6682 point primary difference, a descriptive sensitivity check only.

The highest secondary score, 89.35877%, restricted substitutions to the eight training-derived fixed indices, with context choosing which one and which original beam to drop. All 665 gains occurred in 39 with zero-based index 33. There were 97 losses overall. Omitting 39 reverses the difference to −0.6070 points. This cannot establish broad transfer. The relative-only secondary scored 87.84568% and had the lowest mean deficit at 2.54092 dB. Secondary scores are exploratory.

All folds were frozen before validation. Separate replay against archived profiles and rankings verified the five-beam budget, replacement membership, warm-up, scenario scores and exclusion recoveries. Calibration and final test stayed reserved. Before interpreting the improvement as a general mechanism, audit the concentration near indices 32 and 33 and compare with a training-derived constant rescue beam under the same five-probe budget.

See [protocol](../../paper/BEYOND64_V1.md), [scores](summary.csv) and [paired block counts](blocks.csv). Run python -m src.beyond64, python -m src.beyond64_score and python -m unittest discover -s tests -p test_beyond64.py with the local development shards, Stage 44 profiles and trajectory archives. Oracle rows in blocks.csv use zero placeholders for substitution counts because only feasibility is computed.
