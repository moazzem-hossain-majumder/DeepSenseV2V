# Study V3 Summary — Option A Synthesis (`f11`), GPU `PanelMixNet` (`f12`), and Hybrid Ensemble (`f13`)

Date: 2026-12-10  
Workspace: `D:\DeepSenseV2V`  
Hardware: NVIDIA GeForce RTX 4060 (8.59 GB VRAM, BF16) + 12-thread CPU  
Protocol: [paper/STUDY_V3_GPU_SYNTHESIS.md](../../paper/STUDY_V3_GPU_SYNTHESIS.md) | Ledger: [comparison_metrics.csv](comparison_metrics.csv)

**Isolation & Verification:** All runs used strictly verified `isolated_v1` shards (`54,604` train / `16,643` val windows, Scenarios 36–39), Stage 44 validation power profiles, and leak-free intact-block inner cross-fitting. Calibration and final-test partitions remained completely untouched. All **16 unit/replay tests** across `test_beyond64.py` (2), `test_trajectory_v1.py` (3), `test_selective_rgb.py` (2), `test_study_v2.py` (5), and `test_study_v3.py` (4) passed with **0 skips and 0 failures**.

---

## 1. Results Comparison (Matched 256-Beam Trajectory-Blocked Protocol)

| Method | Top-1 Exact (%) | Top-5 Exact (%) | Top-5 Within-3 dB (%) | Avg. Power Loss (dB) | Severe >10 dB (%) | Omit-39 $\Delta$ vs GPS | LOSO Min vs $R_0$ | Op Rule |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Analytic Geometry (`K=5`, prior ref) | — | — | 78.04% | 5.02 dB | — | — | — | Prior ref |
| Swin-B3 Adaptation (Fabiani-style on 4-scen)* | 13.20% | 36.77% | 52.20% | 9.15 dB | 39.59% | — | — | Prior neural |
| Spread GPS Benchmark (`shift_9`) | 8.08% | 19.40% | **84.80%** | 4.60 dB | 13.92% | 0.00 pp | -3.83 pp | Baseline |
| Previous `beyond64_v1/primary` ($R_0$) | 8.30% | 19.86% | **87.62%** | 2.67 dB | 8.06% | +1.67 pp | 0.00 pp | Standing Ref |
| Previous `beyond64_v1/relative` | 8.20% | 20.14% | 87.85% | 2.54 dB | 7.48% | +3.16 pp | -1.20 pp | Prior |
| Previous `beyond64_v1/fixed` (S39-conc.) | 8.84% | 20.54% | 89.36% | 2.80 dB | 8.10% | **-0.61 pp** | -2.28 pp | Fragile |
| Simple Control (`const_rescue_1`, S39-conc.) | 8.08% | 20.92% | 90.49% | 2.80 dB | 7.89% | **-0.80 pp** | -2.47 pp | Non-context |
| **F12: GPU `PanelMixNet` Set-Cover (RTX 4060)** | 8.21% | **41.47%** | 81.80% | 3.57 dB | 10.98% | -6.57 pp | -8.24 pp | MISS |
| **F13: Hybrid `f11` + `f12` Ensemble** | 8.66% | 21.85% | 88.31% | 2.13 dB | 6.31% | -0.12 pp | -1.79 pp | MISS |
| **F11: Option A (`blend_gated_g15`)** | **8.53%** | 20.49% | **90.11%** | **2.09 dB** | **5.56%** | **+1.94 pp** | **+0.27 pp** | **PASS** |

*\*Repository-matched EfficientNet-B3/Swin adaptation from `ablation_results.csv`. External literature papers (`Fabiani et al.`, `Mollah et al.`, `Gao et al. CLBP`) evaluate on different protocols (64-beam vs 256-beam, random 60/20/20 splits, different sensors, or linear-ratio APL averaging) and cannot be directly leaderboard-ranked without protocol harmonization.*

---

## 2. Detailed Breakdown of Families 11–13

1. **Family 11 (`f11_synthesis_hgb_panel_slot`) — Operational `PASS`:**
   - **Representative Selected (all 4 folds):** `blend_gated_g15` (50/50 factorized `HistGradientBoosting` + `ExtraTrees` over `4x64` panel candidates + circular `REL`/`PAIRS` + scenario-balanced anchors, gated by `P(K64 exclusion) > 0.15`).
   - **Per-Scenario (3-seed mean `(218, 42, 7)`):** `s36 = 89.24%`, `s37 = 98.41%`, `s38 = 85.79%`, `s39 = 87.01%`; macro = **`90.1121%` ± `0.2787%`** (`seed 218 = 90.4223%`, `seed 42 = 90.0312%`, `seed 7 = 89.8827%`).
   - **Paired Block-Bootstrap CIs:** **`+5.3075 pp`** vs GPS (`[+1.2412, +7.5840]`) and **`+2.4914 pp`** vs `beyond64_v1/primary` (`[+0.3589, +4.1305]`), strictly positive in both comparisons.
   - **Precision & Cost Efficiency:** `78.74%` fallback rate (keeps GPS on nearly 4/5 windows), `766.0` K64 exclusions rescued vs only **`63.0` wrong-switch losses (`12.2:1` gain/loss ratio)**, lowest mean power deficit (**`2.0861 dB`**), and lowest severe miss rate (**`5.56%`**).

2. **Family 12 (`f12_gpu_neural_setcover`, RTX 4060 CUDA):**
   - **Key Finding — Exact-Beam vs Power-Utility Paradox Reconfirmed on Deep Set-Cover:** Training `PanelMixNet` end-to-end across all 256 beams more than **doubled exact Top-5 accuracy to `41.47%`** (beating Swin-B3 adaptation's `36.77%` and GPS's `19.40%`), and lifted Scenario 39 from `71.59%` to `79.27%` (`+30 pp` over unconstrained neural baselines at `48–52%`).
   - **Why `3 dB` Success Dropped (`81.80%`):** Without tight GPS anchoring, unconstrained 256-beam set selection lost `1,143` windows where GPS `shift_9` succeeded (especially Scenario 38: `68.24%`), underscoring why GPS-anchored residual/risk gating (`f11`) outperforms unconstrained neural prediction on physical link reliability.

3. **Family 13 (`f13_gpu_hybrid_ensemble`):**
   - Representative `shift9_w25` across all 4 folds reached `88.3108%` (`2.1265 dB` deficit) — strong S36 (`88.82%`) and S39 (`85.97%`), but blending `f12` probabilities added `275.3` wrong-switch losses (vs `63.0` in pure `f11`), dropping Scenario 38 to `80.84%`.

---

## 3. Bottom-Line Status
- **New Standing Robust Reference:** **`f11_synthesis_hgb_panel_slot` (`90.1121%` macro, `2.0861 dB` deficit)** replaced `beyond64_v1/primary` (`87.6207%`, `2.6669 dB`), passing every prespecified operational, seed-stability, LOSO, and bootstrap criterion cleanly on validation while leaving calibration and final test untouched.
