# Post-lock comparison and replay plan

F14 remains the primary frozen GPS model. All added selectors use the existing development windows only, excluded from fitting. This is exploratory work after seeing earlier results. No new policy is scored on calibration or test. The retrospective replay reads only the existing frozen choices, contexts and profiles for the prespecified diagnostic questions. No drive-level replication is implied.

## Comparisons

- Train the archived six-layer GPS encoder with cross-entropy alone or with its original ranking loss. Seeds 218, 42 and 7, four excluded scenarios. Hold out trailing whole blocks covering at least 10% of eligible histories in each of the three training scenarios. Normalize on the remainder. AdamW at 0.0001, 512 examples per step, clip at 1, BF16, stop after three epochs without a 0.001 inner objective improvement, at most 30 epochs. Restore the best qualifying checkpoint. Report cap hits separately. These runs started before the first two receipts were reviewed. No outer feedback determines stopping. This assesses the training procedure, without refitting on the inner holdout.
- Build each list from all 256 beams with five successive marginal gains on 128 training profiles. Compare nearest neighbors with supervised tree leaves. For the latter, train 64 extremely randomized trees on deficits capped at 15 dB using the same seven inputs. Sample two training profiles per reached leaf per tree with replacement using each of the three seeds. Compare 3 dB coverage, capped power utility, and their equal normalized mixture. Include the existing 30 dB capped greedy rule. Retain all contrasts and the common GPS warm-up. No arm promotion.
- Estimate equal-scenario differences from F14 with 4,000 paired whole-block resamples, seed 218. Treat these as descriptive marginal intervals without multiplicity adjustment. Compare on the same 16,643 windows, including the warm-up. Report per-seed variation separately.

## Checks

Verify frozen shards and decisions, reconstruct the 64 candidates, reproduce the previous GPS, fixed and F14 block scores, estimate uncertainty against the retrospective ceiling, and isolate the calibration reversal by scenario and recording block. Compare CPU service time, model memory and complexity on development histories. Verify the mathematical exchange identities numerically. Provide a standalone audit of exported results that requires no checkpoints. This is a separate computational check by the same assistant. An independent research group has not replicated the work.
