# Study V2 Summary — Mandatory Audit, Simple Controls, and 10 Experiment Families

Date: 2026-12-10  
Workspace: `D:\DeepSenseV2V`  
Protocol: [paper/STUDY_V2_FAMILIES.md](../../paper/STUDY_V2_FAMILIES.md) | Tracker: [paper/ANTIGRAVITY_TRACKER.md](../../paper/ANTIGRAVITY_TRACKER.md)

**Scope & Isolation Status:** Executed exclusively on verified `isolated_v1` shards (`54,604` train / `16,643` val windows across Scenarios 36–39), verified `swin_comparison_v1` RGB caches, and Stage 44 validation power profiles. Calibration and locked-test partitions remained completely untouched. All 12 unit/replay tests (`test_beyond64.py`, `test_trajectory_v1.py`, `test_selective_rgb.py`, `test_study_v2.py`) passed with zero skips and zero failures after completion.

---

## 1. Mandatory Audit Findings (`results/audit_beyond64_v1/`)

1. **Codebook Semantics & Cross-Panel Boundary Wrapping:**
   - Per `src/beam_reconstruction.py`, indices `0..255` concatenate four 64-beam planar subarrays (`pwr1`: 0–63, `pwr2`: 64–127, `pwr3`: 128–191, `pwr4`: 192–255). These are array/codebook ordering IDs, **not** calibrated physical azimuth angles.
   - Across `249,645` single-beam circular relative candidate evaluations (`REL`) in validation, **`99,494` (`39.85%`) wrap across `255 <-> 0`** and **`242,583` (`97.17%`) cross 64-beam subarray boundaries**.
2. **Power Quality & Replay Verification:**
   - Zero `NaN/Inf`, zero `-120 dB` clipping entries, zero global-max exact ties, and zero adjacent duplicate profiles across all 16,643 validation windows. Mean frame-to-frame power step is `0.50–0.64 dB`.
   - Exact replay verified against archived Stage 44 profiles (`gps` baseline = `84.80456%`).
3. **Beam 32/33 Empirical Concentration:**
   - `K64` excluded any within-3-dB beam on `1,949` windows: `549` in S36 (`10.49%`), `3` in S37 (`0.06%`), `555` in S38 (`16.49%`), and `842` in S39 (`26.49%`).
   - Beams `{32, 33}` (panel 0 midpoint) are empirically within 3 dB on **`86.49%`** of all Scenario 39 windows (neighbors `24..29, 36..41`: `8.43%`), and rescue **`837` of `842`** S39 exclusions (`782` of `782` in block `39:8`). They are also within 3 dB on `71.62%` of S36 and `47.89%` of S38 windows.
   - In archived `beyond64_v1/fixed` (`89.3588%`), **100.0% of all 665 gains** came from beam `33` (`93.99%` in block `39:8`), and omitting Scenario 39 reversed its delta vs GPS to **`-0.6070 pp`**. By contrast, `beyond64_v1/relative` (`87.8457%`) obtained `42.98%` of gains from beams `{32, 33}` and retained **`+3.1636 pp`** over GPS when omitting Scenario 39.

---

## 2. Matched Simple Five-Probe Controls vs Archived Beyond-K64 (`results/controls_v1/`)

| Control / Archived Arm | s36 | s37 | s38 | s39 | Macro (%) | $\Delta$ GPS (pp) | 95% Block CI vs GPS | Loss (dB) | Omit-39 $\Delta$ GPS | Rescued / Gains / Losses |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `gps_unchanged` (`shift_9`) | 88.22 | 98.54 | 80.87 | 71.59 | **84.8046** | 0.0000 | — | 4.5967 | 0.0000 | 0 / 0 / 0 |
| `const_rescue_1` (outside K64, post-warmup) | 87.53 | 97.94 | 79.74 | 96.76 | **90.4926** | **+5.6880** | [+0.365, +8.717] | 2.7960 | **-0.8043** | 797 / 803 / 106 |
| `const_rescue_1_any` (outside base) | 87.53 | 97.49 | 79.74 | 67.63 | 83.0973 | -1.7072 | [-2.274, -0.703] | 4.6949 | -0.9551 | 0 / 0 / 251 |
| `const_rescue_1_allwin` (incl. warm-up) | 87.45 | 97.47 | 79.71 | 67.54 | 83.0421 | -1.7625 | [-2.344, -0.718] | 4.6955 | -0.9974 | 0 / 0 / 260 |
| `const_rescue_2` (2 fixed beams, outside K64) | 88.16 | 98.46 | 79.77 | 87.61 | 88.4977 | +3.6931 | [-0.272, +5.895] | 2.6118 | -0.4129 | 523 / 529 / 64 |
| `fixed_5_nogps` (zero GPS) | 90.41 | 91.65 | 19.52 | 87.57 | 72.2889 | -12.5157 | [-23.501, -7.664] | 3.7780 | -22.0142 | 1324 / 1423 / 3200 |
| `fixed_rel_offset` (constant offset) | 87.78 | 97.45 | 83.51 | 70.34 | 84.7687 | -0.0359 | [-0.859, +0.773] | 3.6913 | +0.3716 | 226 / 226 / 253 |
| `fixed_rel_pair` (constant pair) | 87.64 | 97.14 | 84.14 | 72.13 | 85.2624 | +0.4578 | [-2.186, +2.240] | 2.9462 | +0.4321 | 391 / 391 / 362 |
| `arch_primary` (standing robust ref $R_0$) | 88.16 | 98.31 | 86.16 | 77.85 | **87.6207** | +2.8161 | [-0.220, +4.596] | 2.6669 | +1.6682 | 475 / 476 / 113 |
| `arch_relative` | 88.16 | 98.31 | 90.64 | 74.27 | **87.8457** | +3.0411 | [+0.383, +5.310] | 2.5409 | **+3.1636** | 484 / 484 / 84 |
| `arch_fixed` (exploratory high) | 87.85 | 98.48 | 79.47 | 91.63 | 89.3588 | +4.5542 | [+0.141, +7.032] | 2.8009 | -0.6070 | 662 / 665 / 97 |

**Key Control Insight:**
1. **`arch_fixed` (`89.36%`) is completely explained—and exceeded—by a single constant training-selected `(beam, slot)` applied outside K64 (`const_rescue_1 = 90.49%`),** which selected `beam 161` in folds 36–38 and `beam 33` in fold 39. Like `arch_fixed`, its entire positive macro gain comes solely from Scenario 39 (`-0.8043 pp` omit-39).
2. **`const_rescue_1_any` (`83.10%`) proves the K64-exclusion gate is crucial:** injecting a fixed beam when it already lies in K64 hurts accuracy (`-1.71 pp`), whereas checking `beam not in K64` leaves GPS intact on routine windows.
3. **By contrast, `arch_relative` (`87.85%`) genuinely reflects contextual adaptation:** constant circular offset (`fixed_rel_offset = 84.77%`) fails to improve over GPS (`-0.04 pp`), whereas contextual selection outperforms it by **`+3.08 pp`** and keeps **`+3.16 pp`** outside Scenario 39.

---

## 3. Master Comparison of the 10 Experiment Families (`results/study_v2/`)

Every family used leak-free intact-block inner cross-fitting for representative selection and 3 matched seeds `(218, 42, 7)` on outer folds. Operational PASS required `delta_ref_pp >= +0.20`, `>= 3` scenario wins vs `R_0`, `loso_ref_min > 0`, and `loss_vs_ref_db <= +0.10 dB`.

| # | Family | s36 | s37 | s38 | s39 | Macro ± Std (%) | $\Delta$ GPS (pp) [95% CI] | $\Delta$ $R_0$ (pp) | Omit-39 $\Delta$ GPS | LOSO Min vs $R_0$ | Loss (dB) | Severe >10dB (%) | Fallback (%) | Resc / Gain / Loss | Op Rule |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | `f01_context_switch` | 88.11 | 98.54 | 85.97 | 74.30 | 86.7304 ± 0.030 | +1.9259 [+0.49, +3.11] | -0.8903 | +1.6661 | -1.2624 | 2.8861 | 8.70 | 81.6 | 308 / 308 / 56 | MISS |
| 2 | `f02_balanced_anchors` | 88.15 | 98.46 | 86.57 | 74.24 | 86.8547 ± 0.167 | +2.0501 [-0.20, +3.89] | -0.7660 | +1.8527 | -1.1600 | 2.7619 | 8.34 | 53.2 | 378 / 378 / 110 | MISS |
| 3 | `f03_slot_risk` | 88.03 | 98.45 | 84.57 | **84.10** | **88.7893 ± 0.031** | **+3.9848** [+0.71, +5.86] | **+1.1687** | +1.1433 | -0.5249 | 2.6616 | 7.72 | 76.3 | 566 / 566 / 57 | MISS |
| 4 | `f04_panel_candidates` | **89.43** | 98.36 | 90.17 | 74.15 | 88.0267 ± 0.161 | +3.2222 [+0.47, +5.44] | +0.4060 | **+3.4434** | -0.7955 | 2.3268 | 6.63 | 56.3 | 543 / 543 / 94 | MISS |
| 5 | `f05_rgb_beyond64` | 88.24 | 98.54 | 86.80 | 74.44 | 87.0043 ± 0.061 | +2.1997 [+0.45, +3.64] | -0.6164 | +1.9858 | -1.0364 | 2.6887 | 8.36 | 79.3 | 352 / 352 / 61 | MISS |
| 6 | `f06_weighted_asymmetric` | 88.06 | 97.93 | 83.09 | 83.10 | 88.0424 ± 0.385 | +3.2379 [-0.10, +5.12] | +0.4218 | +0.4830 | -1.1852 | 2.7304 | 8.10 | 27.8 | 539 / 541 / 139 | MISS |
| 7 | `f07_power_deficit` | 88.17 | 98.44 | 84.73 | 74.65 | 86.4978 ± 0.080 | +1.6932 [-0.16, +3.09] | -1.1229 | +1.2405 | -1.5406 | 2.7101 | 8.44 | 64.0 | 317 / 317 / 97 | MISS |
| 8 | `f08_model_classes` | 87.85 | 98.40 | 84.15 | 83.50 | 88.4726 ± 0.468 | +3.6680 [+0.18, +5.64] | +0.8519 | +0.9237 | -0.7445 | **2.1989** | **6.12** | 50.5 | 585 / 585 / 122 | MISS |
| 9 | `f09_exclusion_gated` | 88.25 | 98.47 | 90.14 | 74.39 | 87.8126 ± 0.057 | +3.0080 [+0.51, +5.13] | +0.1919 | +3.0775 | -1.0711 | 2.4852 | 7.33 | 80.2 | 464 / 464 / 65 | MISS |
| 10 | `f10_causal_multihorizon_ema` | 88.20 | 98.09 | **90.36** | 74.55 | 87.8034 ± 0.126 | +2.9989 [+0.31, +5.24] | +0.1828 | +3.0129 | -1.1593 | 2.4335 | 7.12 | 43.9 | 482 / 482 / 90 | MISS |

### Matched Controls in Family 5 (`f05_rgb_beyond64/summary.csv`) and Sensitivity in Family 2 (`f02_balanced_anchors/drop_dominant_block.csv`)
- **Family 5 RGB vs Matched Controls (3-seed mean):**
  - Synchronized RGB (`f05_rgb_beyond64`): **`87.0043%`** (`2.6887 dB`)
  - Permuted RGB during training (`rgb_permuted_train`): **`86.9727%`** (`-0.0316 pp` difference)
  - Shuffled RGB at evaluation (`rgb_shuffled_eval`): **`86.9058%`** (`-0.0984 pp` difference)
  - Matched GPS without gate (`gps_matched`): `86.6160%` (difference stems from conservative gating fallback `79.3%` vs `36.6%`, not aligned visual information).
- **Family 2 Drop-Dominant-Block Sensitivity (`seed 218`):** Dropping the single dominant K64-exclusion block (`37:3` / `38:10`) from anchor mining and retraining changed S36 `-0.057 pp`, S37 `0.000 pp`, S38 `+0.654 pp`, and S39 `+3.460 pp` (when round-robin switched anchors).

---

## 4. Scientific Synthesis & Standing Conclusions

1. **Why All 10 Families Missed the Strict 4-Part Operational Criterion:**
   Every family split into one of two regimes depending on whether fixed Scenario 39 anchors were strongly leveraged:
   - **High-Macro / S39-Assisted Regime (`f03_slot_risk` `88.79%`, `f08_model_classes` `88.47%`):** Improved S39 to `83.5–84.1%` (vs `R_0`'s `77.85%`), beating `R_0` overall (`+0.85` to `+1.17 pp`) and even matching/beating `R_0` in `loss_db` (`f08` achieved a record-low **`2.1989 dB`** and `6.12%` severe misses via factorized `HistGradientBoosting` / RF / depth-12 ET), yet conceded `1.6–2.0 pp` on Scenario 38 (`84.1–84.6%` vs `R_0`'s `86.16%`), causing `loso_ref_omit39` to fall negative (`-0.52` to `-0.74 pp`).
   - **Generalizable S36–38 Regime (`f04_panel_candidates` `88.03%`, `f09_exclusion_gated` `87.81%`, `f10_causal_multihorizon_ema` `87.80%`):** Pushed Scenarios 36 and 38 up to **`89.43% / 90.36%`** with strong **omit-39 GPS improvements of `+3.01` to `+3.44 pp`** and very low deficits (`2.33–2.49 dB`), beating `R_0` on Scenarios 36, 37, and 38 (`3/4` wins in `f04` and `f09`), yet scored `~74.2–74.6%` on Scenario 39 vs `R_0`'s `77.85%`, failing `loso_ref_omit38 <= 0`.

2. **Best Supported vs Highest Exploratory Scores (Validation Only):**
   - **Best Supported Robust Model (`arch_relative` / `f09_exclusion_gated` / `f04_panel_candidates`):** Cross-panel geometry + exclusion gating achieves `87.81–88.03%` macro (`+3.01` to `+3.22 pp` over GPS, 95% block CI strictly above 0, **`+3.08` to `+3.44 pp` when omitting Scenario 39**, `2.33–2.49 dB` mean deficit).
   - **Highest Neural Contextual Macro (`f03_slot_risk`):** **`88.7893%`** (`+3.9848 pp` over GPS, CI `[+0.71, +5.86]`, `0.031 pp` seed std, `+1.1433 pp` omit-39, `565.7` rescues vs only `57.3` losses = **9.9:1 gain/loss ratio**).
   - **Lowest Mean Power Deficit (`f08_model_classes`):** **`2.1989 dB`** (cut by `52%` from GPS's `4.5967 dB`, severe >10 dB misses cut from `13.92%` to **`6.12%`**).
   - **Highest Simple Non-Contextual Control (`const_rescue_1`):** **`90.4926%`** (fragile S39 beam-33 effect; `-0.8043 pp` omit-39; matches/explains `arch_fixed` `89.3588%`).
   - **RGB Verdict:** Neither prior aligned K64 fusion (`84.59%` / `84.80%`) nor Study V2 beyond-K64 fusion (`f05 = 87.00%` vs `rgb_permuted_train = 86.97%`) shows meaningful causal visual benefit beyond matched GPS controls.

3. **Why the Search Stopped:** Completed the full prespecified **10-family experimental budget** authorized by the user; per handoff protocol, execution is now **paused** prior to project closeout and manuscript preparation to request the user's decision on next steps.
