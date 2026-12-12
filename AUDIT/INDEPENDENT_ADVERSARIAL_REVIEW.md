# Independent adversarial review of F14

12 December 2026 · Internal second-reader review of the repository snapshot. This is an AI-assisted audit, with no independent drive collection, external peer review or fresh evaluation of reserved examples.

**Verdict.** The aggregate evidence supports a narrower result on logged beam sweeps in four previously studied scenario families. It does not establish superiority to published systems, generalization to new drives or a causal benefit from the continuous objective alone. Retain F14 as primary and constrained optimization as exploratory.

## Aggregate cross-check

I recomputed equal-seed, equal-scenario averages from [scenario rows](../results/locked_eval_v1/test_scenarios.csv). Lower average power loss (APL) and fewer deficits above 10 dB are better.

| Policy | Within 3 dB (%) | APL (dB) | Above 10 dB (%) |
|---|---:|---:|---:|
| GPS | 79.639 | 4.457 | 15.091 |
| Constant | 80.350 | 3.898 | 13.541 |
| F11 | 83.369 | 3.049 | 10.386 |
| F14 | 84.106 | 2.884 | 9.803 |

- F14 improves within-3-dB coverage over GPS in all four scenarios. The macro gain is 4.47 percentage points. The window-weighted gain is 901 net successes over 19,631 windows, or 4.59 points. Do not mix the denominators.
- Averaging across seeds, 995.33 of 1,021 new successes come from outside-K64 exclusion cases (97.49%). Only 995.33 of 3,193 exclusions are rescued (31.17%). There are also 120 losses. Scenario 38 accounts for 2,038 exclusions and 519.33 rescues. Leaving K64 does not itself establish a physical panel change.
- The [sensitivity audit](../results/final_audit/ci_sensitivity_audit.csv) gives F14 minus F11 APL of −0.165 dB, with a 95% macro block-bootstrap interval of [−0.224, −0.022]. Equal-block weighting changes the estimand to −0.099 dB with a t interval of [−0.225, 0.027]. Leave-one-block estimates range from −0.201 to −0.040. Report both weighting schemes. Thirteen blocks limit precision, windows overlap and seeds reuse observations. Sign flips require symmetry.
- [Scenario 38 risk quintiles](../results/locked_eval_v1/s38_risk_quintiles.csv) have severe rates of 0.72%, 0.90%, 17.30%, 38.23% and 27.84%. The final reversal rules out a monotone empirical trend. These are logged power deficits. They do not measure network outage or throughput.

## Attribution and mathematical checks

1. [F14 decoding](../src/study_v3_f14_power.py) and [fold 37](../results/study_v3/f14_power_aware_f11/fold37.json) show that the policy changes its gate on scenario 37 to a 1.5 dB gap threshold. The other folds use a binary score threshold of 0.15. Interpret the F11 comparison as a policy contrast. Isolating the training target requires holding the gate and decoder fixed.
2. The [locked evaluator](../src/locked_eval_v1.py) considers 173 templates. Invalid or duplicate actions can yield the same set. The oracle uses labels to select the best available candidate including the base after warm-up. It bounds this menu only. First-slot performance uses the stored order and needs a separate ranking justification.
3. For nonnegative normalized beam scores, define the empty-set maximum as zero. Each sample's marginal gain is the positive part of the new score minus the current maximum, hence decreases with set inclusion. Nonnegative averaging preserves monotonicity and submodularity. This standard property alone cannot establish novelty.
4. For a single exchange, let G be the true addition gain at the original set and L the true removal loss. Adding first and then removing costs between zero and L by diminishing returns, so G − L ≤ Δ ≤ G. A positive G − λL for λ ≥ 1 certifies improvement only with exact quantities. Two tied maxima of value C with all other scores zero each have zero individual removal loss but joint loss C. No finite multiplier on their summed losses guarantees safety for two removals.
5. In the six-state illustration, five masses of 0.17 plus 0.15 sum to one. Specify beam 128 as weak in the first five states and the fallback as 0.2 dB below the maximum where applicable. The example illustrates a possible ranking reversal. Numerical checks alone cannot prove a universal result.

## Provenance and remaining limits

I verified the recorded SHA-256 values for the protocol, evaluator, summary, scenario rows and combined aggregate CSV against the [receipt](../results/locked_eval_v1/freeze.json). The evaluator checks checkpoints and validation before export but writes the receipt after scoring. Matching hashes demonstrate file consistency. They cannot independently date the freeze, enforce a single invocation or establish absence of all historical reads. Preserve the [protocol](../paper/LOCKED_EVAL_PROTOCOL_V1.md) and evaluator unchanged. I inspected no individual locked predictions or reserved data.

Any additional comparisons designed after these results are exploratory. Separate matched local reimplementations from published numbers under different splits, beam budgets or metrics. Independent replication and priority claims remain outside what this internal audit can establish.
