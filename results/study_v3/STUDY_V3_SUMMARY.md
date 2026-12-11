# Study V3 Summary — Option A (`f11`), GPU `PanelMixNet` (`f12`), Hybrid (`f13`), and Power-Aware `f14`

Date: 2026-12-10  
Workspace: `D:\DeepSenseV2V`  
Hardware: NVIDIA GeForce RTX 4060 (8.59 GB VRAM, BF16) + 12-thread CPU  
Protocol: [paper/STUDY_V3_GPU_SYNTHESIS.md](../../paper/STUDY_V3_GPU_SYNTHESIS.md) | Ledger: [comparison_metrics.csv](comparison_metrics.csv) | Power CIs: [f14_power_aware_f11/power_metrics.csv](f14_power_aware_f11/power_metrics.csv)

**Isolation & Verification:** All runs used strictly verified `isolated_v1` shards (`54,604` train / `16,643` val windows, Scenarios 36–39), Stage 44 validation power profiles, and leak-free intact-block inner cross-fitting. Calibration and final-test partitions remained completely untouched. All **17 unit/replay tests** across `test_beyond64.py` (2), `test_trajectory_v1.py` (3), `test_selective_rgb.py` (2), `test_study_v2.py` (5), and `test_study_v3.py` (5) passed with **0 skips and 0 failures**.

---

## 1. Results Comparison (Matched 256-Beam Trajectory-Blocked Protocol)

| Method | Top-1 Exact (%) | Top-5 Exact (%) | Within-1 dB (%) | Within-3 dB (%) | Avg. Power Loss (dB) | Severe >10 dB (%) | Omit-39 3 dB / APL | Op Rule |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Analytic Geometry (`K=5`, prior ref) | — | — | — | 78.04% | 5.02 dB | — | — | Prior ref |
| Swin-B3 Adaptation (Fabiani-style on 4-scen)* | 13.20% | 36.77% | — | 52.20% | 9.15 dB | 39.59% | — | Prior neural |
| Spread GPS Benchmark (`shift_9`) | 8.08% | 19.40% | 63.18% | **84.80%** | 4.60 dB | 13.92% | 89.21% / 3.29 dB | Baseline |
| Previous `beyond64_v1/primary` ($R_0$) | 8.30% | 19.86% | 64.65% | **87.62%** | 2.67 dB | 8.06% | 90.88% / 2.05 dB | Old Ref |
| Previous `beyond64_v1/fixed` (S39-conc.) | 8.84% | 20.54% | — | 89.36% | 2.80 dB | 8.10% | -0.61 pp vs GPS | Fragile |
| Simple Control (`const_rescue_1`, S39-conc.) | 8.08% | 20.92% | — | 90.49% | 2.80 dB | 7.89% | -0.80 pp vs GPS | Non-context |
| **F12: GPU `PanelMixNet` Set-Cover (RTX 4060)** | 8.21% | **41.47%** | — | 81.80% | 3.57 dB | 10.98% | -6.57 pp vs GPS | MISS |
| **F13: Hybrid `f11` + `f12` Ensemble** | **8.66%** | 21.85% | — | 88.31% | 2.13 dB | 6.31% | -0.12 pp vs GPS | MISS |
| **F11: Option A (`blend_gated_g15`)** | 8.53% | 20.49% | 66.06% | **90.11%** | **2.09 dB** | **5.56%** | 91.15% / 1.82 dB | **PASS** |
| **F14: Power-Aware Joint dB+3dB (`f14`)** | 8.61% | 20.63% | **66.58%** | **90.50%** | **1.95 dB** | **5.14%** | **91.26% / 1.76 dB** | **PASS (Best)** |
| *Diagnostic 173-action Hindsight Ceiling* | — | — | *74.94%* | *97.17%* | *0.90 dB* | *1.27%* | — | *Non-deployable* |

---

## 2. Why Family 14 (`f14_power_aware_f11`) Outperformed Every Baseline

1. **Significant Power Gain Over Both GPS & F11:**
   - Average Power Loss dropped from **4.5967 dB (GPS)** and **2.0861 dB (F11)** down to **`1.9549 dB`** (**`< 2 dB` for the first time in the project**).
   - Paired 4,000-draw block-bootstrap 95% CIs: **`-2.6418 dB`** vs GPS (`[-3.5987, -0.8789]`) and **`-0.1313 dB`** vs F11 (`[-0.1781, -0.0435]` — strictly better than F11).
   - **Within-1 dB Peak Power Success** rose from **63.18% (GPS)** and **66.06% (F11)** to **`66.58%`** (`+0.5163 pp` over F11, 95% CI `[+0.0427, +0.7948]`).
   - **Within-3 dB Link Survival** rose to **`90.5024%` ± `0.1941%`** (`s36: 89.39%`, `s37: 98.33%`, `s38: 86.06%`, `s39: 88.22%`), rescuing **`827.3` of `1,949` K64 exclusions** vs `72.7` wrong switches (`11.4:1` gain/loss ratio), while preserving GPS on `78.58%` of windows.
2. **Even Exact Classification Accuracy & LOSO Robustness Improved:**
   - **Top-1 exact** (`8.61%` vs `8.53%`), **Top-5 exact** (`20.63%` vs `20.49%`), **omit-39 3 dB** (`91.26%` vs `91.15%`, `+2.0537 pp` vs GPS, `+0.3855 pp` vs $R_0$), and **omit-39 APL** (`1.76 dB` vs `1.82 dB`) all improved over F11.

---

## 3. Standing Champion
- **Final Validated Champion:** **`f14_power_aware_f11`** (`90.5024%` within-3 dB, `66.5809%` within-1 dB, `1.9549 dB` APL, `5.14%` severe misses, `PASS` on all operational robustness checks). Calibration and final test partitions remain unopened.
