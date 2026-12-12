# Power evidence and research gap — 12 December 2026

Author evidence notes. Retain F14 for the original study. All new model comparisons below are exploratory and post-lock. Only existing aggregate reports were consulted for the completed test.

## Where prior work ends

- [Va et al., Inverse Multipath Fingerprinting](https://arxiv.org/abs/1705.05942) already optimize candidate selection for power-loss probability using position fingerprints in V2I. Treat empirical power-aware selection as prior art. The new nearest-neighbor control is inspired by that idea, with different features, loss and setting.
- [DeepSense 2023 challenge](https://deepsense6g.net/beam_prediction_challenge_2023) already describes 4×64 V2V power profiles, future GPS prediction and APL. These ingredients cannot independently support novelty.
- [CLBP](https://research.polyu.edu.hk/en/publications/clbp-a-cross-modal-loss-tolerant-beam-prediction-framework-for-v2/) studies missing modalities and reports power-loss reductions. [Mollah et al.](https://arxiv.org/abs/2602.13606) examine multimodal prediction with a reported top-15 operating point. Neither headline score establishes a numerical comparison with this five-probe protocol. These are targeted source checks, not an exhaustive priority search.

## Narrow contribution to defend

At a nominal 500 ms horizon and exactly five probes, distinguish the failure of a 64-candidate generator from the failure to select a useful member. How much deficit can be recovered by replacing beams outside that pool, and how often does the replacement destroy a successful shortlist? Pair this accounting with a constant replacement, binary F11 and continuous-power F14. The evidence supports a conditional comparison of policies. It does not isolate one causal training objective or guarantee a field gain.

For window i, define D(S) as maximum logged power across all 256 indices minus maximum logged power in S, in dB. If S is contained in K64, D(S) = D(K64) + [D(S) − D(K64)]. The first term is unavoidable inside the pool. For an unrestricted list the second can be negative. Report both cases separately. An index outside K64 need not belong to another physical panel. Use “outside K64” unless actual panel changes are verified.

## Existing test evidence

[Aggregate test](../results/locked_eval_v1/test_summary.csv) and [scenario counts](../results/locked_eval_v1/test_scenarios.csv) cover 19,631 windows in 13 blocks. F14 lowered equal-scenario mean deficit from 4.4573 to 2.8843 dB versus GPS, a 1.5730 dB reduction, and from 3.8979 dB versus constant rescue. Its within-3-dB rate was 84.11% versus 79.64% and 80.35%. Severe deficits above 10 dB were 9.80% versus GPS at 15.09%. These are relative logged power comparisons, not absolute dBm, throughput or outage.

Of 3,193 exclusions, F14 recovered 995.3 per seed on average. Of 1,021 newly successful windows, 97.49% were exclusion recoveries. The 120 lost successes per seed also matter. Counts pool windows and cannot be divided by total windows to reproduce macro differences. Scenario 38 alone contributed 2,038 exclusions. The F14 versus F11 deficit contrast (−0.1646 dB) has a block-bootstrap interval below zero but an equal-block t interval crossing zero. See [claim ledger](../FINAL_CLAIM_CONSISTENCY_REPORT.md). Report this sensitivity alongside the main result.

## Implementation correction

The [evaluator](../src/locked_eval_v1.py) reads each [fold JSON](../results/study_v3/f14_power_aware_f11/). The dB weights for excluded scenarios 36–39 are 0.65, 1.00, 0.35 and 0.65 respectively. Scenario 37 requires predicted K64 deficit above 1.5 dB. The other folds require predicted exclusion probability above 0.15. All use a 1.5 removal penalty and a 0.005 score margin. The suffix in shift_9 is nine observations over nominally 1.6 s, not a nine-index displacement. The true utility inequality holds for one swap. The fitted scores and simultaneous two-slot eviction do not inherit a guarantee. Exact top-five can disagree with power utility in a constructed example. The example alone cannot explain the differences between architectures.

## New development comparison

[Protocol](POWER_NEIGHBORS_V1.md) · [code](../src/power_neighbors.py) · [summary](../results/power_neighbors_v1/summary.csv) · [scenarios](../results/power_neighbors_v1/scenarios.csv) · [block decomposition](../results/power_neighbors_v1/blocks.csv)

A GPS-conditioned library uses 128 nearest training histories and selects five beams greedily across 256 to reduce capped deficit (30 dB). All policies are evaluated without clipping. The constant list and one-exchange controls reached 3.680 and 2.730 dB. Direct selection reached 1.710 versus F14 at 1.955 dB, difference −0.245 dB, descriptive paired 95% range [−0.602, +0.062]. The within-3-dB rate fell from 90.50% to 87.15% and severe misses increased from 5.14% to 5.43%. Scenario 39 accounts for about 94% of the net mean reduction. Excluding it reduces the advantage to 0.019 dB. Scenario 38 illustrates the metric conflict, with only 0.013 dB less deficit but 10.83 percentage points fewer within-3-dB hits.

Do not replace F14 or reuse its test to select this method. The result motivates measuring both deficit severity and threshold success on fresh recordings. No fresh recordings were evaluated. For reproduction use python -m src.power_neighbors and python -m pytest -q tests/test_power_neighbors.py with the local isolated training and validation shards, Stage 44 validation references, trajectory and F14 validation choices. In blocks.csv F14 totals are seed averages. In summary.csv lo and hi refer to the paired APL difference versus F14.
