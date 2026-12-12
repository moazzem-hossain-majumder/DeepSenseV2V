# Published decision rules adapted to development validation

These are post-lock controls. The [plan](../../paper/PUBLISHED_CONTROLS_V1.md) adapts [Va et al., Sec. V-A](https://arxiv.org/pdf/1705.05942) and [Morais et al., Algorithm 2](https://arxiv.org/pdf/2205.09054). Their original sites, position representation, codebooks and split protocols differ. These comparisons reproduce ranking rules, without reproducing the papers' reported scores.

| Rule | Exact best in five (%) | Within 3 dB (%) | Average loss (dB) | Above 10 dB (%) |
|---|---:|---:|---:|---:|
| F14 | 20.63 | 90.50 | 1.955 | 5.14 |
| GPS trajectory | 19.40 | 84.80 | 4.597 | 13.92 |
| AvgPow | 58.31 | 79.63 | 4.836 | 16.45 |
| KNN-128 | 49.14 | 86.82 | 2.126 | 7.45 |
| KNN-16 sensitivity | 36.53 | 86.14 | 2.047 | 6.35 |

All methods select five of 256 beams at the same horizon. The adapted controls share a Euclidean index on seven standardized GPS-derived features fitted on training histories from the three other scenarios. F14 uses its existing feature pipeline. AvgPow pools linear powers over 128 neighbors in place of a fixed location bin. KNN counts winning beam IDs. Equal scores favor lower IDs. Fewer than five distinct winners require zero-vote padding in 194 of 15,931 eligible KNN-128 cases and 6,872 KNN-16 cases. Interpret the latter cautiously.

[All windows](all.csv) include eight common GPS warm-up decisions per sequence. [Excluding warm-up](eligible.csv), within-3-dB rates are 90.83% for F14 and 86.98% for KNN-128. Rates average scenarios equally, weighting windows within scenario and averaging the three F14 seeds. Intervals are row minus F14, paired percentile ranges from 4,000 draws resampling [11 blocks](blocks.csv) within scenario. KNN-128 minus F14 is −3.68 points [−5.16, −2.97] for coverage and +0.171 dB [−0.270, +0.624] for average loss. The latter remains inconclusive. Both KNN variants and AvgPow recover the exact best more often than F14. Reused validation and small block counts limit inference.

From the repo root with training caches, validation shards, trajectory and F14 choices available, run `python -m src.published_controls` then `python -m src.render_published_controls`. The [manifest](freeze.json) records training folds and hashes of private choices before scoring. Run `python -m pytest tests/test_published_controls.py` locally or exclude `local_data` for public checks. No new calibration or test comparison was made.
