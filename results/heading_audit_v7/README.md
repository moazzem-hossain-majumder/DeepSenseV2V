# Post-review heading and feedback checks

Decision for discussion revision e347ad1 — pause submission. The earlier experimental finding is specific to the baseline heading estimator. The audit uses the same 14,240 previously explored development targets. No new test or calibration evaluation. Run python -m src.heading_audit_v7 with the original local CSVs, isolated development shards and v5 geometric caches.

## Heading-only intervention

At each block start take the first GPS row as the anchor. At each CSV row up to the last permitted input, update the heading from anchor to current position when separation reaches 3 m, then reset the anchor. Until the first update retain the original short-segment angle. Reuse the degree-coordinate convention, original relative displacement forecast, geometric score and recorded index corrections. Check every original ordered pool against the v5 cache. This uses longer past context. Timestamp and interpolation limitations remain.

| Mean receiver GPS segment speed | Windows | Original exclusions | Held | Removed | New |
|---|---:|---:|---:|---:|---:|
| Below 0.5 m/s | 2,726 | 1,600 | 34 | 1,566 | 0 |
| 0.5 to below 3 m/s | 1,068 | 10 | 49 | 10 | 49 |
| At least 3 m/s | 10,446 | 42 | 53 | 0 | 11 |
| Total | 14,240 | 1,652 | 136 | 1,576 | 60 |

The aggregate reduction of 91.77% describes availability of at least one useful beam among 64. No five-probe selector has been refitted here. A blanket hold can hurt moving histories. Neither estimated speed nor this intervention identifies actual vehicle stops, line of sight or causal propagation events.

Using [v6 counts](../mechanism_v6/val_overlap.csv), sum hits minus gps_hits over rows with slow false, multiply by 100 and divide by the summed n. Divide summed saved_db by the same denominator. Exchange 64 changes moving-only coverage by −0.051 points and increases mean deficit by 0.0043 dB under window weighting. The previously reported complement of slow and near includes an extra 409 slow, farther windows.

## RF initialization sensitivity

The tracker maintains a five-beam neighborhood on its previous winning panel using feedback from exactly L rows ago. The sweep variant uses all 256 measured powers at each of the first L rows of each 187-row sequence to initialize L chains. The fixed variant begins each chain with indices 30–34. Both score positions 28–187. At lag 24, averaging scenarios equally gives 84.54% and 2.111 dB with sweep initialization, versus 80.02% and 3.568 dB with fixed initialization. The latter cannot change panels. This is a sensitivity check, not a best cold-start tracker. Shorter lags have fresher feedback. The reviewer's heading lookup has not been independently rebuilt here.

Before further claims, compare a speed-conditional held-heading pool, source-fitted lookup, matched learned reranker, exchange and hybrid feedback policies at identical budgets. Count acquisition costs. Previously opened recordings cannot become an untouched test by changing the horizon.
