# Five-beam power and reliability tradeoff

This post-lock comparison uses 16,643 development windows in 11 blocks. The original F14 test remains closed. No variant met all targets. Keep F14 as the locked paper result.

The primary single replacement reduced mean logged power deficit from 1.95486 to 1.63289 dB, a reduction of 0.322 dB (16.47%). Severe deficits fell from 5.1427% to 4.4678%. Within-3-dB success fell from 90.5024% to 89.3539%. The paired descriptive range for the mean deficit difference was −0.594 to −0.024 dB. All four leave-one-scenario-out mean differences remained negative. Scenario 36 itself worsened from 1.835 to 1.849 dB and lost 3.88 percentage points of success.

The stricter secondary variant changed 39.31% of decisions and reached 1.69798 dB, 90.40379% within 3 dB, and 4.46138% above 10 dB. Its paired deficit range versus F14 was −0.459 to +0.047 dB. The unconstrained variant reached 1.63009 dB but only 89.31793% within 3 dB. The primary and unconstrained variants are close. Do not attribute the improvement to enforcing constraints alone. Counts estimated from training neighbors do not guarantee target-scenario coverage.

A lower deficit means a better available beam relative to the logged maximum. Absolute link power and throughput were not measured in this experiment. The 128-neighbor library requires access to training profiles at prediction time. No additional probes are assumed.

[Protocol](../../paper/CONSTRAINED_POWER_V1.md) · [Summary](summary.csv) · [Scenarios](scenarios.csv) · [Blocks](blocks.csv)

Local reproduction requires the isolated development shards, archived F14 validation choices for seeds 218, 42, 7, trajectory choices and Stage 44 validation profiles. Run python -m src.power_neighbors, python -m src.constrained_power, python -m src.constrained_score and python -m pytest -q tests/test_power_neighbors.py tests/test_constrained_power.py. The choice receipts include hashes of local inputs. Run in a separate workspace if regenerating an existing study. All lo/hi columns are paired differences versus F14. Rates use percentage points and loss uses dB. Block rates average across seeds before paired resampling.
