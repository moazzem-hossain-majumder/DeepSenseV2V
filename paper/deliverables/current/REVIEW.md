# Independent review guide

Read DeepSense-V2V.pdf and supplement.pdf. Each source ZIP contains its own TeX entry point and bibliography. The manuscript ZIP also contains the four figures. The evidence is available at https://github.com/moazzem-hossain-majumder/DeepSenseV2V under results/phase2_v9, results/phase3_v9 and results/review_v10. The repository README gives replay instructions.

## Question for the reviewer

Does the evidence justify using five probes for near-optimal received power when partial RF feedback is delayed? Assess the contribution of the combined tracker against the best simple control at each delay. Please distinguish exact beam recovery, within-3-dB coverage, severe misses and modeled outage. Identify any result that depends on the statistical procedure, the reference power or the simulator.

## Seven checks in this revision

1. **Decision and controls.** AC-Bayes remains primary for coverage. Table I includes fixed mix at all three delays. At one slot AC-Bayes reaches 97.36% versus 95.06%. For exact post-probe recovery it loses 42.70% to 80.79%. Table S3 reports actual belief modes or persistence predictions before probing. An unordered set alone has no point prediction.
2. **Uncertainty.** The 13 previously examined blocks yield 9 favorable individual contrasts. All 13 leave-one-block-out estimates are positive. They share observations. The adjusted sign-flip and Romano–Wolf probabilities disagree at 5%, as do the simultaneous intervals. The mean deficit difference remains inconclusive. Table S2 and paired.csv give the comparisons.
3. **Link interpretation.** Range-model rankings change with reference level and clipping. The per-sweep reference in Table S6 requires all 256 logged powers. The static alternative in Section VIII uses target-scenario training sweeps and leaves the selected sets unchanged. Both give small modeled rate differences. Neither measures delivered throughput.
4. **Adaptive probing.** The offline bound permits 18 of 45 targets. Eight are met. In a separate grid, fixed K dominates 12 of 42 adaptive points on both cost and outage, allowing equality on one dimension. Warm-up consumes five probes per row. The delayed bound includes realized saturation slack. Split-Calib uses fallbacks.
5. **Synthetic replication.** The 96-drive manifest appeared alongside results. A new 64-drive-per-condition protocol and runner were committed at aff393d before execution. Table S8 reports all eight conditions. The gain falls from 8.44 to 7.12 percentage points when missing differences and delayed features start at zero. This follow-up uses the same channel realizations. These are synthetic analytical comparisons. No additional field drives or independent road confirmation are claimed.
6. **Streaming.** The replay reproduces 16,796 primary decisions. A single numerical tie for the responsibility variant leaves observed deficit unchanged. The original CPU profile and second replay give different times. See complexity_profile.csv and streaming.csv. Decision timing excludes sensing, input preparation and the observation call.
7. **Reproduction.** The public checks replay block-level inference, test observability and startup, check displayed values and compare archive contents. Raw road data, fitted caches and checkpoints remain local. A public checkout alone cannot regenerate road predictions from raw data.

This AI-assisted discussion copy requires author verification, human authorship work and a venue-policy check before submission. No submission or acceptance is implied.
