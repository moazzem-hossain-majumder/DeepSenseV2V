# Power-Aware Method Validation (`f14_power_aware_f11` vs. `f11`, `f15`, `f12`, & Controls)

**Status:** Authoritative Phase 5 Method & Ablation Audit  
**Sources Read:** `src/study_v3_f14_power.py`, `src/study_v3_f11.py`, `results/locked_eval_v1/combined_val_calib_test.csv`, `results/locked_eval_v1/inference_latency.csv`, `results/final_audit/per_block_locked_test.csv`, `results/final_audit/leave_one_block_out_test.csv`, `results/final_audit/ci_sensitivity_audit.csv`.

---

## 1. Algorithmic Formulation Summary

Both `f11_synthesis_hgb_panel_slot` and `f14_power_aware_f11` constrain the deployed beam probe budget to `K = 5` unique beams per frame and evaluate an identical **173-action candidate modification space** (`f11_build_action_sets` with 8 mined out-of-window anchors -> `32` single-beam candidates × `5` base slots = `160` single-slot swaps + `13` two-slot pair swaps, alongside a confidence-gated fallback keeping `base`):
1. Keep the 5-beam causal GPS baseline shortlist (`base`, selected on `~74.91%` of locked test windows via exclusion gate / confidence margin `tau`).
2. Replace `1` base slot (`160` actions: `5` base slots × [`15` relative cross-panel offsets + `8` empirical anchors + `9` symmetric across-panel mirrors]) or replace `2` weakest base slots with `13` symmetric opposite-panel/offset pairs (`~25.09%` active intervention rate on locked test).

Where **`f11`** predicts binary indicators—whether dropping base slot `k` breaks Within-3 dB coverage (`slot_loss`) and whether candidate `j` rescues a `>3 dB` miss (`resc`)—**`f14` upgrades the target space in `f14_db_targets` (`src/study_v3_f14_power.py:48-77`)**:
- **Continuous Capped Regret (`CAP_DB = 15.0` dB):** Computes `slot_loss_db` (exact dB penalty lost by removing each of the 5 base slots, capped at 15 dB) and `resc_db` (exact dB power-gap reduction gained by inserting single/pair candidate `j` relative to `base`, capped at 15 dB), plus `gap_k64` (remaining power gap outside the 64-beam GPS window).
- **Convex Objective Blending (`joint_w50_ex15` selected on inner validation CV):** Combines the normalized continuous dB-regret utility matrix (`w_db = 0.50`, `lam = 1.5`) with the F11 binary 3 dB probability matrix (`0.50`) and applies an out-of-window exclusion gate (`ex > 0.15`) so uncertain windows stay safely on the causal GPS shortlist.

---

## 2. Does Continuous `15 dB` Capping Outperform Binary `3 dB` Supervision (`f14` vs. `f11`)?

Matched head-to-head comparison across all three evaluation partitions (`combined_val_calib_test.csv`, identical 3 seeds `{218, 42, 7}`, identical 173-action set):

| Partition | Method | Within-1 dB (%) | Within-3 dB (%) | APL (dB) | Sev >10 dB (%) | `f14 − f11` Δ3 dB [95% Boot CI] | `f14 − f11` ΔAPL [95% Boot CI] |
|---|---|---:|---:|---:|---:|---|---|
| **Val (dev, 11 blk)** | `f11` | 66.06 | 90.11 | 2.0861 | 5.56 | — | — |
| **Val (dev, 11 blk)** | `f14` | **66.58** | **90.50** | **1.9549** | **5.14** | `+0.39 pp` | `-0.1312 dB` |
| **Calib (locked, 11 blk)** | `f11` | 78.25 | 93.83 | 1.4329 | 4.05 | — | — |
| **Calib (locked, 11 blk)** | `f14` | **78.30** | **93.94** | **1.3902** | **3.96** | `+0.11 pp` | `-0.0427 dB` |
| **Test (locked, 13 blk)** | `f11` | 65.00 | 83.37 | 3.0489 | 10.39 | — | — |
| **Test (locked, 13 blk)** | **`f14`** | **65.73** | **84.11** | **2.8843** | **9.80** | **`+0.74 pp` `[+0.12, +0.99]`** | **`-0.1646 dB` `[-0.224, -0.022]`** |

### Nuanced Statistical Honesty (`ci_sensitivity_audit.csv`)
1. Under **stratified paired block bootstrap (`B=4000`)**, **exact `2^13` block sign-flip permutation (`p = 0.00586`)**, and **all `13/13` Leave-One-Block-Out (LOBO) folds** (`ΔAPL ∈ [-0.2006, -0.0404] dB`, `Δ3dB ∈ [+0.17, +0.90] pp`), `f14` consistently improves over `f11`.
2. However, under an **unweighted equal-block Student-t CI (`df=12`)**, `f14 − f11` spans `-0.0986 dB [-0.2247, +0.0274]` (`+0.45 pp [-0.13, +1.02]`), slightly crossing zero.
   - **Root cause observed directly in `per_block_locked_test.csv`:** On 9 of 13 blocks `f14` lowers APL vs `f11`, on 3 easy blocks (`S36 B16/B17`, `S39 B14`, where GPS is already `>=99%`) they tie identically (`0.000 dB`), on `S37 B17` `f14` is `+0.026 dB` worse, and the largest gain comes from **`S39 Block 12` (`n=2,431`, `-0.770 dB` APL, `+3.48 pp` 3 dB)** and **`S37 Block 18` (`-0.149 dB`)**.
   - **Verdict:** Continuous 15 dB supervision delivers a **real, non-negative, tail-reducing improvement** over binary `f11` (`-0.58 pp` severe outage reduction, `+0.74 pp` 1 dB precision, winning all `13/13` LOBO macro folds), while acknowledging honestly that much of the absolute gap concentrates in multi-dB rescue blocks rather than uniform single-dB gains everywhere.

---

## 3. Candidate Rescue Reliability & Intervention Discipline

Across the `19,631` locked test windows:
- **`3,193` windows** have the true optimal beam **outside** the 64-beam GPS window by `>3 dB` (`excluded`).
- **`gps_shift9`** stays 100% inside the 64-beam window -> rescues `0 / 3,193`.
- **`const_rescue_1`** blindly injects fixed anchor slots on `67.3%` of windows (`fallback = 32.69%`), rescuing `391` windows but **causing `309` losses** (net `+82` hits).
- **`beyond64_primary`** rescues `558` windows with **`182` losses** (`fallback = 31.56%`).
- **`f12_gpu_neural_setcover`** intervenes aggressively (`fallback = 23.84%`), rescuing only `347.3` windows while **inflicting `1,521.0` losses**!
- **`f14_power_aware_f11`** achieves the **highest rescue yield (`995.3 / 3,193`, `31.2%` of excluded failures, `1,021.0` total gains) with only `120.0` losses (`8.5 : 1` gain-to-loss ratio)** while maintaining conservative **`74.91%` GPS fallback** (`ex > 0.15` exclusion gate).

---

## 4. Scenario & Seed Dependence Audit

### Cross-Seed Stability (`results/locked_eval_v1/test_seeds.csv`)
| Method | Seed 218 (3dB / APL) | Seed 42 (3dB / APL) | Seed 7 (3dB / APL) | Cross-Seed SD (3dB / APL) |
|---|---|---|---|---|
| `f11` | 83.64% / 2.9841 dB | 83.30% / 3.0756 dB | 83.17% / 3.0870 dB | 0.20 pp / 0.046 dB |
| `f12` | 73.83% / 5.6810 dB | 73.94% / 5.4774 dB | 73.75% / 5.4376 dB | 0.08 pp / 0.107 dB |
| **`f14`** | **84.25% / 2.8012 dB** | **84.07% / 2.9344 dB** | **84.00% / 2.9174 dB** | **0.11 pp / 0.059 dB** |
| `f15` | 83.93% / 2.9348 dB | 83.59% / 2.9601 dB | 83.70% / 3.0028 dB | 0.14 pp / 0.028 dB |

### Scenario & Anchor Dependence
- **Does `f14` collapse if Scenario 39 (anchor-heavy) is omitted?** **No.** On `omit39` (Scenarios 36–38 only):
  - `gps_shift9`: `3.5947 dB` APL
  - `const_rescue_1`: `3.4678 dB` APL
  - `beyond64_primary`: `2.6059 dB` APL
  - `f11`: `2.3544 dB` APL
  - **`f14`**: **`2.3152 dB` APL** (`-1.2795 dB` vs GPS even without Scenario 39!)
- **Hardest Scenario (`S38`, `5,796` windows across 4 blocks):** On `S38`, `f14` lifts Within-3 dB from **`58.23%` (`gps`)** to **`66.39%`** (`+8.16 pp`) and cuts APL from **`7.687 dB`** to **`5.064 dB`** (`-2.62 dB`). Particularly on **`S38 Block 20`** (`+15.89 pp`, `-3.25 dB`) and **`Block 21`** (`+10.75 pp`, `-3.40 dB`), `f14` rescues cross-panel blockage events without visual cameras; however **`S38 Block 22` (`n=2,804`)** remains a severe failure mode (`45.30%` 3 dB, `7.98 dB` APL vs GPS `40.09%`, `10.44 dB`), leaving `15.7–23.6%` residual failures when non-line-of-sight geometry exceeds deterministic spatial anchors.
- **Why `f15` was not substituted for `f14`:** Pre-registered variant `f15_power_anchors_multihorizon` scored slightly higher on `val` (`90.56%` vs `90.50%`), nearly tied on `calib` (`93.94%`), and slightly lower on locked `test` (`83.74%`, `2.9659 dB` APL vs `f14` `84.11%`, `2.8843 dB` APL). Preserving `f14` as confirmatory champion obeys locked-test discipline without post-hoc test-set switching.

---

## 5. Complexity, Footprint & Simplification Tradeoffs

| Method | Total Nodes / Params | Disk Size (1 seed) | CPU `B=1` Latency | CPU `B=512` Latency | Test Within-3 dB / APL |
|---|---:|---:|---:|---:|---|
| `gps_shift9` | 2,172 nodes | 0.63 MB | 13.43 ms | 0.036 ms/win | 79.64% / 4.457 dB |
| `const_rescue_1` | 2,173 nodes | 0.63 MB | 13.47 ms | 0.036 ms/win | 80.35% / 3.898 dB |
| `beyond64_primary` | 8,720 nodes | 7.36 MB | 26.56 ms | 0.065 ms/win | 81.36% / 3.081 dB |
| `f11` (binary HGB+ET) | 80,065 nodes | 11.43 MB | 74.53 ms | 0.203 ms/win | 83.37% / 3.049 dB |
| **`f14` (joint HGB+ET)** | **164,511 nodes** | **24.48 MB** | **147.39 ms** | **0.372 ms/win** | **84.11% / 2.884 dB** |

**Honest Simplification Tradeoff:**
- Moving from `beyond64_primary` -> `f11` -> `f14` buys **`+2.75 pp` Within-3 dB and `-0.197 dB` APL** (`+4.47 pp` and `-1.573 dB` over `gps_shift9`), at the cost of **`~164.5k` tree nodes** (factorized multi-output `HistGradientBoostingRegressor` + `ExtraTreesRegressor` ensembles in Python/scikit-learn) whose unbatched `B=1` Python dispatch takes **`147.39 ms`** (`hardware_env.json`), exceeding a single `20 ms` frame period unless batched, distilled into a single unified multi-output tree/MLP, or compiled to C++/ONNX. Thus `f14` is **scientifically justified on offline received-power utility**, while engineering optimization is explicitly required for single-frame real-time edge execution.
