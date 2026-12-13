# Experiments after the development study

The four-scenario paper proceeds with its existing evidence. These designs are optional follow-up studies for a future project with suitable data or hardware. Freeze acquisition eligibility, comparisons, exclusions, practical margins and sample size before inspecting outcomes. Choose drive count from a precision target for the drive-level contrast and realistic between-drive variability. If that variability is unknown, collect a separate planning pilot. Repeated windows or seeds cannot substitute for independent drives.

## A. Replicate the alternative-only finding on independent drives

**Question and hypothesis.** Do the frozen pooled RGB and GPS arms differ in useful alternative recovery on new routes? The directional prediction is lower recovery for RGB.

**Design and data.** Follow the [external replication protocol](paper/EXTERNAL_REPLICATION.md). Register independent acquisition IDs, route/day clusters, clock alignment, compatible codebook and complete target power profiles. Apply the six recorded checkpoints and original preprocessing. Pair identical windows. Keep GPS, RGB and analytic geometry outputs for each drive. The original transfer estimates came from different training folds, so compare direction and magnitude without requiring numerical identity.

**Endpoints and decision.** Primary endpoint is the RGB-minus-GPS difference in alternative-only success over all eligible windows. Report exact and within-3-dB success separately. Average seeds within windows and give independent drives equal weight. Use a whole-drive interval, clustering at route if repeated drives share a route and the target is route generalization. A wholly negative interval supports directional replication, a wholly positive one contradicts it, and an interval crossing zero leaves it unresolved.

## B. Test a training-objective mechanism

**Question and hypothesis.** Does accounting for near-maximum power in supervision improve the five-beam decision in the same architecture?

**Design and data.** Compare hard-label cross-entropy against one specified soft-target loss assigning equal mass to beams within 3 dB of the target maximum. Freeze the loss definition before fitting. Use authorized training-only shards with complete profiles. Match architecture, sensor inputs, initializations, example order, epochs, update count, optimizer, checkpoint criterion and compute budget. Any tuning uses inner training scenarios. Cross both objectives with GPS and GPS plus RGB. Freeze predictions before evaluation on independent drives.

**Endpoints and decision.** Primary contrast is soft minus hard within-3-dB success for the RGB arm. Report alternative-only success and exact hit jointly, plus best-of-five deficit and the objective-by-modality contrast as secondary outcomes. Pair by seed and drive. Average seeds first, then form drive-level intervals. Improvement in total success with higher alternative recovery supports the proposed remedy on this architecture. An upper bound at or below zero contradicts the predicted improvement. An unresolved interval or alternative-only gain accompanied by lower total success is insufficient.

## C. Freeze geometric candidate diversity

**Question and hypothesis.** Does distributing five choices across a fixed GPS ranking improve power success beyond taking the first five?

**Design and data.** Before new-drive evaluation, freeze the trained coordinate mapping, angle convention, tie order and width-20 ranks 0, 4, 9, 14, 19. Compare against contiguous top five on identical GPS histories, with a matched learned K20 scorer as a secondary baseline. Preserve five outputs in every policy. Record the full downstream power profile for evaluation. Keep width 40 a secondary frozen comparator. Do not choose width using replication outcomes.

**Endpoints and decision.** Primary is spread minus contiguous within-3-dB success. Pair by drive as in A and report every drive, severe-miss rate and best-of-five dB deficit. Separate oracle exclusion from within-set ranking misses. A positive interval supports this particular fixed rule, a negative interval favors contiguous selection, and overlap with zero leaves the choice unresolved.

## D. Measure actual radio cost and link utility

**Question and hypothesis.** Can a fixed-five policy improve delivered payload per scheduled interval while meeting a predeclared packet-reliability requirement?

**Design and data.** Use an instrumented 60-GHz link with a documented codebook, synchronized clocks, calibrated mounting and known panel concurrency. Randomize or counterbalance policy order within drive segments. Compare fixed GPS spread, contiguous GPS, learned five-beam ranking and a feasible scheduled sweep. Match offered load, update interval, MCS policy and airtime opportunities. Log acquisition, inference, command, switching, dwell, feedback, chosen beam, ACK, retries and delivered bytes. Charge multi-frame sweeps for all occupied frames.

**Endpoints and decision.** Primary is delivered payload per elapsed scheduled second. Specify the reliability margin before collection. Report packet delivery, latency distribution and deadline misses. Use paired run or drive summaries with clustered intervals and report hardware clock resolution. Support requires a positive throughput contrast and reliability within the agreed margin. Failure of either criterion precludes the deployment claim. Offline power profiles alone cannot perform this experiment.

## December 10 execution order and fixed budgets

1. **Current paper, exploratory selector check.** Test whether the spread advantage survives changes to ordering and whether coverage alone predicts final quality. Use the four excluded-scenario validation score files and fixed five outputs. Compare contiguous ranks against integer-spaced ranks over 5, 10, 20, 40 and 64, reversed tie priority, and a uniformly shuffled top-20 ordering at seeds 42, 7 and 13. Compare oracle availability with actual within-3-dB selection, exact hit, panel and index dispersion, gained and lost windows. One CPU pass per policy, zero fits. Positive gains across scenarios support descriptive consistency. Similar shuffled performance weakens a spacing-specific interpretation.
2. **Feasibility only.** Ask whether five objectives give finite gradients and lower their own loss on the isolated Stage 117 training sample. Hold the 20 candidates, 569-to-128-to-1 residual head, unbounded score addition, full batch of 16, 50 AdamW updates at 0.001, zero weight decay and clipping at 1 fixed. Pair GPS and GPS plus stored visual descriptors for seeds 42, 7, 13. Compare hard CE, temperature-3 soft CE, pairwise, CE plus pairwise, and listwise probability mass on candidates within 3 dB of the candidate maximum. Cost is 1,500 CPU updates. Report training fit only. Failure flags optimizer or loss suitability on this fixture. Success cannot authorize a generalization claim.
3. **Future extensions in A–D above.** A needs six frozen passes per new drive. B would require 150 twelve-epoch fits for five objectives, two arms, three seeds and five partitions, contingent on isolated inputs. C needs one ordering per window plus three matched learned seeds. D requires repeated physical runs with all four policies and a fixed hardware schedule. Deterministic selectors need no model seed. Use three matched checkpoints for learned methods and average within drive. No external drive or hardware trial is scheduled for this retrospective study.
