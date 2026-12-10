# Independent checks against cf27e55 · 10 December 2026

**Major revision.** The contribution is a retrospective measurement of where the five-beam decision loses power opportunity. The primary split interaction remains inconclusive. The new selector analysis is post hoc.

## What changed in the evidence

The GPS ordering comes from historical relative motion, a training-fitted circular offset and an included-validation choice of coordinate convention. The score uses a clipped distance kernel. The same score ordering defines the eligible set and first-five baseline. No target power enters selection. Holding that ordering fixed, width 20 takes ranks 0, 4, 9, 14 and 19. It keeps two of the original five. Mean pairwise circular index distance grows from 2.00 to 8.19. This proxy ignores steering patterns and panel seams.

| Eligible ranks | Eligible within 3 dB | Five selected within 3 dB | Exact hit |
|---|---:|---:|---:|
| 5 | 78.04% | 78.04% | 54.79% |
| 10 | 82.58% | 80.77% | 39.73% |
| 20 | 84.75% | 83.03% | 25.43% |
| 40 | 86.07% | 74.92% | 14.39% |
| 64 | 86.62% | 64.86% | 12.92% |

At width 20, five spread ranks gain 6.26 pp and lose 1.26 pp against contiguous geometry. On 5.44 pp of all windows they gain while all five spread selections remain on the first-ranked panel. The improvement is therefore mostly possible within one panel. At width 40 only one of the original first five remains. The oracle-to-selection gap rises from 1.72 to 11.15 pp despite a larger eligible set. The mean count of useful candidates rises from 4.75 to 5.12. Greater availability alone cannot explain the selected result. [Blocks](results/rank_sensitivity/blocks.csv) · [Summary](results/rank_sensitivity/summary.csv) · [Figure](results/rank_sensitivity/width.png)

Reversing tie priority gives 83.02%. Uniformly sampling five distinct ranks from the same top 20 gives 69.78%, 70.28% and 70.03% at seeds 42, 7 and 13. These controls support the importance of which ranks are retained. They do not isolate the effect of spacing from retaining rank zero. There is no independently selected optimal width.

## Uncertainty and selection

The width-20 gain is +5.00 pp with a conditional 95% interval of +2.92 to +7.49. It is positive in 10 of 11 blocks. Block 36:10 loses 3.61 pp. Scenario gains in order are +1.64, +2.71, +7.13 and +8.49 pp. Dropping one block gives +3.81 to +5.81 pp and dropping one scenario gives +3.83 to +6.11 pp. The deterministic policy has no initialization variability. The shuffle seeds test order sensitivity. The three learned seeds are repeated fits. The 4,000 draws resample blocks jointly within scenario, preserving window counts and averaging the four scenario rates. These intervals are descriptive and unadjusted across explored widths and endpoints. Independent drives and confirmatory statistical power remain unestablished.

## Architecture, fairness and mechanism

The full-codebook comparison trains separate matched shifted-window models with GPS and optional frozen pooled EfficientNet-B3 inputs. The K20 visual reranker has different regularization and narrower eligibility. The latter's 84.71% oracle exclusion share applies only to its greater-than-10-dB misses. Geometry leads full-codebook fusion overall but learned GPS leads both on S39. No blanket camera benefit follows. The prior article omits the matched S39 GPS value of 90.27% alongside RGB 83.04% and geometry 62.16%. Add it to the human account. The computation verified the Stage 299 comparison, all 297 matched arm/block/seed rows and 13 diagnostic tables. [Evidence matrix](PUBLICATION_CLAIM_MATRIX.md)

The training probe used 16 deliberately selected recoverable training failures. All 30 fits reduced their own loss. Pairwise ranking with stored visual descriptors fit 16/16 at each seed, compared with 12/16, 11/16 and 12/16 for hard CE. This is memorization on an unbounded K20 head with a candidate-relative target. It cannot explain the full-codebook network, select a loss, or establish a validation gain. [Per-seed fits](results/objective_probe/training_fit.json) · [Design](EXPERIMENTAL_ROADMAP.md)

## Physical interpretation and remaining checks

The 60 GHz receiver uses four groups of 64 beams. Codebook order lacks verified mounting and angular calibration here. Phase rotation, directional Doppler dispersion and pointing retention have different dependencies. Vehicle heading, range, rotation and transverse motion affect pointing. Nominal 0.5 s forecasting and unresolved image clock offsets limit timing claims. Both candidate widths output five. Probing all eligible beams is an offline oracle. Keep assumed 100 μs dwell and 20 ms frames separate from the measured CPU forward-pass fixture. Switching, feedback, scheduling and throughput remain unmeasured. [Physical evidence](PHYSICAL_LAYER_VALIDATION.md)

[Data access](DATA_ISOLATION_AUDIT.md) · [Prior work](NOVELTY_GAP_ANALYSIS.md) · [Reproduction](REPRODUCIBILITY_STATUS.md) · [Author decisions](IEEE_TVT_FINAL_READINESS.md)
