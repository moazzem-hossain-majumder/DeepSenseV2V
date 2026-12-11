# Final Statistical & Per-Block Confirmatory Audit

Read-only audit recomputed directly from `data/processed/locked_eval_v1/{calib,test}_{36..39}.npz`, `results/locked_eval_v1/choices_{calib,test}_{36..39}.npz`, and `data/processed/publication_v1/manifest.jsonl`. Zero frozen files were altered.

## 1. Split Identity Separation (All 4 Scenarios)

- **Train:** `54,604` windows across `41` recording blocks
- **Validation (dev/model-selection):** `16,643` windows across `11` recording blocks
- **Held-out Calibration:** `14,025` windows across `11` recording blocks
- **Held-out Locked Test:** `19,631` windows across `13` recording blocks
- **Overlaps across all split pairs (blocks / sequences / input rows / target rows):** `0` / `0` / `0` / `0` (`PASS_ZERO_OVERLAP`).

## 2. Why `B = 4,000` Bootstrap Draws Do Not Equal 4,000 Independent Recordings

The locked test set contains **13 contiguous recording blocks** (`3` in S36, `3` in S37, `4` in S38, `3` in S39). Within any 3-block scenario, multinomial block resampling has only `C(5, 3) = 10` distinct weight vectors per scenario. Therefore, `B = 4,000` stratified block-bootstrap draws eliminate Monte Carlo jitter *conditioned on those 13 blocks*, **not** finite-sample uncertainty from having only `13` unseen blocks across the same 4 scenarios. To test sensitivity to this small-N block count, `ci_sensitivity_audit.csv` compares:

1. Stratified paired block bootstrap (`B = 4,000`)
2. Equal-block paired Student-t 95% CI (`df = 12`)
3. Exact paired block sign-flip permutation test (`2^13 = 8,192` permutations)
4. Window-weighted micro average (`N = 19,631`, reported strictly without IID window CIs)
5. Full 13-fold Leave-One-Block-Out (LOBO) `[min, max]` range

## 3. Summary of Key CI & LOBO Findings (`test` Split)

- `f14_vs_gps` / `within_3db_pp` (`stratified_block_bootstrap_B4000`): `+4.4675` [+2.1751, +5.9385]
- `f14_vs_gps` / `apl_db` (`stratified_block_bootstrap_B4000`): `-1.5730` [-1.8750, -0.7863]
- `f14_vs_gps` / `within_3db_pp` (`equal_block_student_t_df12`): `+4.1077` [+1.1426, +7.0728], exact sign-flip p=0.00391
- `f14_vs_gps` / `apl_db` (`equal_block_student_t_df12`): `-1.3267` [-2.1524, -0.5009], exact sign-flip p=0.00391
- `f14_vs_gps` / `within_3db_pp` (`window_weighted_micro_19631`): `+4.5897` N/A
- `f14_vs_gps` / `apl_db` (`window_weighted_micro_19631`): `-1.5672` N/A
- `f14_vs_gps` / `within_3db_pp` (`lobo_13fold_range`): `+4.4675` [+3.2985, +5.1568]
- `f14_vs_gps` / `apl_db` (`lobo_13fold_range`): `-1.5730` [-1.7363, -1.0948]
- `f14_vs_ctrl` / `within_3db_pp` (`stratified_block_bootstrap_B4000`): `+3.7560` [+2.6495, +5.1066]
- `f14_vs_ctrl` / `apl_db` (`stratified_block_bootstrap_B4000`): `-1.0135` [-1.2013, -0.6827]
- `f14_vs_ctrl` / `within_3db_pp` (`equal_block_student_t_df12`): `+4.3058` [+0.7367, +7.8749], exact sign-flip p=0.00293
- `f14_vs_ctrl` / `apl_db` (`equal_block_student_t_df12`): `-1.0240` [-1.8652, -0.1829], exact sign-flip p=0.00879
- `f14_vs_ctrl` / `within_3db_pp` (`window_weighted_micro_19631`): `+4.1465` N/A
- `f14_vs_ctrl` / `apl_db` (`window_weighted_micro_19631`): `-1.0912` N/A
- `f14_vs_ctrl` / `within_3db_pp` (`lobo_13fold_range`): `+3.7560` [+3.3449, +4.2552]
- `f14_vs_ctrl` / `apl_db` (`lobo_13fold_range`): `-1.0135` [-1.0799, -0.8359]
- `f14_vs_f11` / `within_3db_pp` (`stratified_block_bootstrap_B4000`): `+0.7371` [+0.1156, +0.9899]
- `f14_vs_f11` / `apl_db` (`stratified_block_bootstrap_B4000`): `-0.1646` [-0.2242, -0.0223]
- `f14_vs_f11` / `within_3db_pp` (`equal_block_student_t_df12`): `+0.4467` [-0.1254, +1.0187], exact sign-flip p=0.00586
- `f14_vs_f11` / `apl_db` (`equal_block_student_t_df12`): `-0.0986` [-0.2247, +0.0274], exact sign-flip p=0.00586
- `f14_vs_f11` / `within_3db_pp` (`window_weighted_micro_19631`): `+0.5858` N/A
- `f14_vs_f11` / `apl_db` (`window_weighted_micro_19631`): `-0.1283` N/A
- `f14_vs_f11` / `within_3db_pp` (`lobo_13fold_range`): `+0.7371` [+0.1717, +0.8996]
- `f14_vs_f11` / `apl_db` (`lobo_13fold_range`): `-0.1646` [-0.2006, -0.0404]

## 4. Critical Block-Level Observations

- **Note on `test_blocks.csv`:** The frozen `results/locked_eval_v1/test_blocks.csv` stored `seed=218` per block; `per_block_locked_test.csv` reports both 3-seed unweighted means (`218, 42, 7`) and exact min/max across seeds.
- **Block win rate (`f14` vs `gps_shift9`):** On Within-3 dB, `f14` matches or exceeds `gps_shift9` on `12/13` test blocks (max block gain `+15.89 pp`, worst block `-0.08 pp`). On APL, `f14` lowers loss on `12/13` blocks (max reduction `-3.40 dB`).
- **Hardest block sensitivity (`S38 Block 22`, `n=2,804`):** `gps_shift9` achieves `40.09%` 3 dB (`10.44 dB` APL), while `f14` improves to `45.30%` 3 dB (`7.98 dB` APL). Even when `S38 Block 22` or `S39 Block 12` is omitted in LOBO, `f14` maintains strict gains over `gps_shift9`, `const_rescue_1`, and `f11` (`APL` lower in `13/13` LOBO folds vs `gps`, `13/13` vs `ctrl`, `13/13` vs `f11`).
- **Validation Selection Bias Separation:** Repeated exploration occurred only on `train`/`val` splits. Both `calib` (`14,025` windows / `11` blocks) and `test` (`19,631` windows / `13` blocks) were frozen and evaluated one-shot; no architecture or hyperparameter was altered after inspecting `test`.
- **Scope Boundary:** All results establish unseen-recording-block generalization within DeepSense 6G Scenarios 36–39, NOT independent replication on unseen cities, antennas, or external V2V campaigns.
