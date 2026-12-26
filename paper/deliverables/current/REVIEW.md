# Independent review guide

Read DeepSense-V2V.pdf and supplement.pdf. Each source ZIP contains its own TeX entry point and bibliography. The manuscript ZIP also contains the four figures. The evidence is available at https://github.com/moazzem-hossain-majumder/DeepSenseV2V under results/phase2_v9, results/phase3_v9, results/review_v10 and results/review_v11. The repository README gives replay instructions.

## Question for the reviewer

Does the evidence justify using five probes for near-optimal received power when partial RF feedback is delayed? Assess the contribution of the combined tracker against the best simple control at each delay. Please distinguish exact beam recovery, within-3-dB coverage, severe misses and modeled outage. Identify any result that depends on the statistical procedure, the reference power or the simulator.

## Eight checks in this revision

1. **Gate activity.** The Gaussian gate changes the clipped GPS weight on 62.09%, 42.21% and 0% of scored decisions with equal scenario weights. At 24 slots the minimum diffusion width exceeds the cutoff. Table S10 reports the alternative scale and disabled control.
2. **Time alignment.** The default extrapolation is 0.5 s. It differs from sensor age. Compare the 2.4 s and recorded-age results in Section X of the supplement. The adapted GPS rule uses nominal extrapolation in Table I.
3. **Scenario dependence.** Figure 2 and Table S12 show the role of Scenario 39 at long delays. These omissions change weights without retraining. The original 13 blocks were previously inspected.
4. **Theory.** Check Proposition 3 and its proof. Table S13 separates signed discrepancies on selected sets. Unknown conditional errors prevent a numerical guarantee.
5. **Mechanism.** Table S14 reports paired counts. At one slot, 20 wins and ten losses occur on panel changes, versus 452 and 95 overall. Counts pool rows, while headline percentages give each scenario equal weight.
6. **Stronger controls.** Table III compares a tuned mixture and a circular rate filter. At 24 slots the tuned mixture has lower mean loss and nearly identical coverage. Table S11 covers a separate six-comparison family. Its one-slot mixture duplicates an earlier comparison. The original adjusted sign-flip and bootstrap results disagree.
7. **Replication.** Tables S15 and S16 show all five new seeds, environments and stress conditions. The protocol and runner were committed at 79f1a86, followed by the road code at 66d6599. Simulation uses an analytical variant. No independent road drives were added.
8. **Scope and reproduction.** The adaptive method, delayed accounting bound and clipping limitations are in the supplement. It meets eight of 45 targets. The public tests check the tables, replay statistics and archive contents. The README lists local inputs needed for a full replay. The Git repository excludes raw data and checkpoints.

This AI-assisted discussion copy requires author verification, human authorship work and a venue-policy check before submission. No submission or acceptance is implied.
