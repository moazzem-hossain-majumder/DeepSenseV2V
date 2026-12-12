# Can an exchange reduce power loss without sacrificing coverage?

Exploratory development evidence only. The [protocol](../../paper/ROBUST_SWAP_V1.md) follows the original locked study. No test or calibration predictions here. F14 remains primary. The proposed contribution is to test a selective local exchange under explicit contamination and threshold assumptions, with a separate accounting of destroyed and recovered successes.

## Decision rule and scope of the bound

Given five F14 beams, examine each of 5 × 251 single substitutions. On each of the same 128 nearest training GPS histories from the other scenarios, compute the best-of-five dB deficit before and after. Veto a swap if even one history crosses from ≤3 to >3 dB or from ≤10 to >10 dB. Let g be the mean decrease in deficit after capping both deficits at 15 dB. Keep the best feasible swap only if 0.98g − 0.02 × 15 > 0. Keep F14 otherwise. Index order breaks equal positive scores.

For a hypothetical mixture of the empirical neighborhood with fraction ε of arbitrary replacement profiles, the paired capped gain on each replacement is at least −15 dB. The expected gain is therefore at least (1−ε)g − 15ε. This is tight on an unrestricted profile space because a profile where only the removed beam is strong attains −15. The break-even fraction is g/(15+g) for g positive. At 2% this becomes a simple 0.30612 dB minimum gain. Each threshold's new failure probability can increase by at most ε under that mixture, since no empirical success is destroyed. The calculation applies to every feasible exchange, including the selected one. It gives no guarantee for uncapped loss or for a real scenario that need not follow this mixture. The 2% is a design assumption without field calibration.

Robust beam alignment has precedent, including [Alcantara Flores, TU Delft thesis](https://resolver.tudelft.nl/uuid:cb26839c-8b65-4ec5-8255-7da50b8fb23d) on mismatched angle distributions. Neither contamination bounds nor thresholding alone establish novelty. The testable contribution here is their combination with per-history constraints on a fixed five-probe forecast and the measured tradeoff.

## Findings

[Summary](summary.csv), [scenarios](scenarios.csv), [blocks](blocks.csv), [Table IX](../../paper/TVT/tables/tab9_robust_swap.tex). All 16,643 validation windows, 11 recording blocks. Weight scenarios equally after averaging windows and seeds within scenario. Ranges are paired 2.5th and 97.5th percentiles of 4,000 within-scenario block resamples (seed 218), row minus three-seed F14. Repeated development reuse, few blocks, training variation and multiple contrasts limit inference.

| Policy | Within 3 dB (%) | Mean loss (dB) | Above 10 dB (%) | Exact (%) |
|---|---:|---:|---:|---:|
| F14 |90.50|1.955|5.14|20.63|
| Earlier constrained |89.35|1.633|4.47|27.45|
| Earlier strict |90.40|1.698|4.46|20.88|
| Capped |89.46|1.675|4.52|27.68|
| Veto only |89.60|1.677|4.58|27.58|
| Gain threshold only (post hoc) |90.55|1.691|4.49|24.17|
| Threshold and veto |90.66|1.690|4.56|24.15|
| GPS transformer |84.38|2.362|9.84|47.86|
| GPS transformer with ranking |85.18|2.412|9.77|51.88|
| Shifted windows GPS |68.56|4.462|18.96|23.61|
| Shifted windows GPS + RGB |48.71|9.772|41.27|29.04|

- Threshold and veto lower mean loss in each scenario. The macro change is −0.265 dB [−0.447, −0.045]. Severe deficits change by −0.578 points [−0.856, −0.088]. Coverage changes by +0.156 points [−0.547, +0.627], falls in S36 and S38, and changes by −0.340 points omitting S39. No established coverage gain or noninferiority.
- Changes affect 52.59% of windows on average. Relative to F14, 1.047% become successes and 0.891% lose success. The post-hoc threshold-only variant loses 1.167% but gains 1.215%, with nearly identical average loss and fewer severe deficits. The veto's independent value is limited. Earlier constrained selection still has lower average loss.
- F14 beats the two new GPS networks on macro 3 dB coverage, while both recover the exact winner much more often. The ranking model beats F14 on both mean loss and coverage in S36. Cross-entropy minus F14 mean loss has a range spanning zero. Do not imply universal superiority.

## Comparator fidelity

- [Mollah et al. position encoder, Eqs. 8–11](https://arxiv.org/pdf/2602.13606). Preserve 512 dimensions, six layers and eight heads. Local changes include nine tokens of heading-relative displacement, train-only scaling, learned time embeddings, final token and a GPS-only classification head. No point cloud or visual fusion.
- [Wang et al., MARA](https://doi.org/10.1109/PIMRC69400.2026.11711825). Test the pairwise-ranking idea with our own loss on the same encoder, adding logistic comparisons between the strongest 16 beams and beams at least 1 dB weaker. No few-shot target labels or modality-specific adaptation. Both GPU controls use one seed (218), four epochs on RTX 4060 and the same short-history fallback as F14. Losses were still decreasing. They are budget-limited component studies. F14 seed 218 alone reached 90.70% and 1.928 dB.
- [Fabiani et al.](https://doi.org/10.1109/IEEECONF60004.2024.10942842). Rescored 24 archived transfer runs after checking all profile arrays against the development shards. Our [shifted-window adaptation](../../src/swin_comparison_training.py) uses five observations throughout, cached EfficientNet-B3 cells, seeds 42/7/13 and 12 epochs. History, features and optimizer differ. Poor transfer of this implementation cannot establish that cameras generally hurt.
- [CLBP](https://doi.org/10.1109/TMC.2026.3674213) uses RGB and LiDAR with simulated missing sensors. LiDAR is outside the GPS/RGB data scope. Its published exact accuracy and MARA's adaptation metric cannot be compared directly with our coverage. No complete-system replication or SOTA claim.

## Dhaka simulator assessment

The [read-only audit](simulation.json) found 600 complete four-panel power records. The four short files sample every 5 seconds and the day export about every 432 seconds. No 500 ms forecasting sequences can be constructed without inventing observations. All peak powers and reported winners agree within file precision, although 24 rounded argmax IDs differ. The exporter uses dBm and orders panels left/front/right/back. The [challenge](https://deepsense6g.net/beam_prediction_challenge_2023) describes front/right/back/left and our loader expects linear power.

Every steering vector has another with absolute inner product above 0.999999. All panels share one array response using sine of global angle. In a matched-noise 50 m sweep over 360 bearings and their mirrors (180°−angle), all original winners remained within 3 dB at the mirror bearing. This is useful for exposing simulator ambiguity. Do not use these records to score or validate F14. Future synthetic stress testing needs continuous 100 ms steps, persistent motion and scatterers, panel-local coordinates, a directional element pattern and a verified codebook mapping. Even then it cannot establish field transfer.

## Reproduction

With private development caches, F14, constrained and archived Swin choices available, run from the root in order. Use a fresh output directory in a separate checkout for a new run. Hash receipts refer to the original local execution. No individual predictions are distributed.

```
python -m src.gps_attention_v1
python -m src.robust_swap_v1
python -m src.guard_ablation
python -m src.robust_score_v1
python -m src.render_robust_swap
python -m src.dhaka_audit PATH_TO_TRUSTED_BACKEND PATH_TO_DATASET_EXPORT
python -m pytest -q tests/test_robust_swap.py
```
