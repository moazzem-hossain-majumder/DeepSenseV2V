# Locked One-Shot Confirmatory Evaluation Report (Calib & Test)

Generated: 2026-12-11T11:22:31+06:00  
Protocol: [LOCKED_EVAL_PROTOCOL_V1.md](../../paper/LOCKED_EVAL_PROTOCOL_V1.md)  
Machine-readable summary: [combined_val_calib_test.csv](combined_val_calib_test.csv)

## 1. Main Ladder Across Val, Held-Out Calib, and Locked Test

| Split | Method | Top-1 | Top-5 Exact | Within-1 dB | Within-3 dB | APL (dB) | Sev >10 dB | Δ3dB vs GPS | ΔAPL vs GPS [95% CI] | Omit-39 APL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| val | `geometry_contiguous` | 12.21% | 54.79% | 71.69% | 78.04% | 5.0171 | 16.73% | -6.77 pp | +0.420 [+0.110, +0.620] | 3.5511 |
| val | `gps_shift9` | 8.08% | 19.40% | 63.18% | 84.80% | 4.5967 | 13.92% | +0.00 pp | 0.000 | 3.2943 |
| val | `const_rescue_1` | 8.08% | 20.92% | 68.89% | 90.49% | 2.7960 | 7.89% | +5.69 pp | -1.801 [-2.648, -0.281] | 3.3611 |
| val | `beyond64_primary` | 8.30% | 19.86% | 64.65% | 87.62% | 2.6669 | 8.06% | +2.82 pp | -1.930 [-2.867, -0.328] | 2.0503 |
| val | `f11_synthesis_hgb_panel_slot` | 8.53% | 20.49% | 66.06% | 90.11% | 2.0861 | 5.56% | +5.31 pp | -2.511 [-3.422, -0.836] | 1.8240 |
| val | `f12_gpu_neural_setcover` | 8.21% | 41.47% | 69.63% | 81.80% | 3.5672 | 10.98% | -3.01 pp | -1.029 [-1.917, +0.470] | 2.9139 |
| val | `f14_power_aware_f11` | 8.61% | 20.63% | 66.58% | 90.50% | 1.9549 | 5.14% | +5.70 pp | -2.642 [-3.599, -0.879] | 1.7628 |
| val | `f15_power_anchors_multihorizon` | 8.62% | 20.74% | 67.81% | 90.56% | 1.9502 | 5.16% | +5.75 pp | -2.646 [-3.623, -0.856] | 1.7663 |
| val | `oracle_173action_ceiling_diag` | 12.68% | 24.12% | 74.94% | 97.17% | 0.9008 | 1.27% | +12.37 pp | -3.696 [-5.065, -1.081] | 0.8752 |
| calib | `geometry_contiguous` | 15.85% | 60.74% | 80.23% | 84.41% | 3.3753 | 12.64% | -4.76 pp | +0.470 [+0.172, +0.900] | 2.8869 |
| calib | `gps_shift9` | 10.07% | 23.65% | 73.70% | 89.16% | 2.9052 | 9.01% | +0.00 pp | 0.000 | 2.2870 |
| calib | `const_rescue_1` | 10.07% | 25.56% | 78.63% | 93.98% | 1.3711 | 3.90% | +4.82 pp | -1.534 [-2.630, +0.055] | 1.6152 |
| calib | `beyond64_primary` | 10.50% | 24.55% | 76.71% | 92.43% | 1.6471 | 5.23% | +3.27 pp | -1.258 [-2.024, -0.135] | 1.5250 |
| calib | `f11_synthesis_hgb_panel_slot` | 10.31% | 24.53% | 78.25% | 93.83% | 1.4329 | 4.05% | +4.66 pp | -1.472 [-2.408, -0.134] | 1.4463 |
| calib | `f12_gpu_neural_setcover` | 6.96% | 45.33% | 76.81% | 87.53% | 2.2782 | 8.31% | -1.63 pp | -0.627 [-1.403, +0.608] | 2.2208 |
| calib | `f14_power_aware_f11` | 10.31% | 24.80% | 78.30% | 93.94% | 1.3902 | 3.96% | +4.78 pp | -1.515 [-2.446, -0.184] | 1.4183 |
| calib | `f15_power_anchors_multihorizon` | 10.81% | 25.57% | 78.24% | 93.94% | 1.3990 | 4.00% | +4.77 pp | -1.506 [-2.470, -0.133] | 1.4514 |
| calib | `oracle_173action_ceiling_diag` | 14.94% | 28.69% | 82.13% | 97.51% | 0.6798 | 0.92% | +8.34 pp | -2.225 [-3.600, -0.822] | 0.6982 |
| test | `geometry_contiguous` | 13.15% | 51.37% | 67.22% | 72.94% | 5.1894 | 18.68% | -6.70 pp | +0.732 [+0.133, +0.970] | 4.1144 |
| test | `gps_shift9` | 10.13% | 19.31% | 62.75% | 79.64% | 4.4573 | 15.09% | +0.00 pp | 0.000 | 3.5947 |
| test | `const_rescue_1` | 10.13% | 20.16% | 63.63% | 80.35% | 3.8979 | 13.54% | +0.71 pp | -0.559 [-0.766, +0.046] | 3.4678 |
| test | `beyond64_primary` | 10.15% | 19.41% | 63.18% | 81.36% | 3.0809 | 10.33% | +1.72 pp | -1.376 [-1.650, -0.599] | 2.6059 |
| test | `f11_synthesis_hgb_panel_slot` | 10.31% | 19.94% | 65.00% | 83.37% | 3.0489 | 10.39% | +3.73 pp | -1.408 [-1.670, -0.754] | 2.3544 |
| test | `f12_gpu_neural_setcover` | 6.07% | 37.46% | 63.41% | 73.84% | 5.5320 | 19.19% | -5.80 pp | +1.075 [+0.021, +1.640] | 4.1598 |
| test | `f14_power_aware_f11` | 10.32% | 19.94% | 65.73% | 84.11% | 2.8843 | 9.80% | +4.47 pp | -1.573 [-1.875, -0.786] | 2.3152 |
| test | `f15_power_anchors_multihorizon` | 10.38% | 20.02% | 65.37% | 83.74% | 2.9659 | 10.18% | +4.10 pp | -1.491 [-1.758, -0.777] | 2.3295 |
| test | `oracle_173action_ceiling_diag` | 14.73% | 24.37% | 76.74% | 95.00% | 0.9975 | 1.81% | +15.36 pp | -3.460 [-4.208, -1.544] | 0.9771 |

## 2. Key Confirmatory Checks (`f14_power_aware_f11` vs Controls on Locked Test)

- **Champion `f14` vs `gps_shift9`:** Within-3 dB = `84.11%` vs `79.64%` (`+4.47 pp`, 95% CI `[+2.18, +5.94]`); APL = `2.8843 dB` vs `4.4573 dB` (`-1.5730 dB`, 95% CI `[-1.8750, -0.7863]`).
- **Champion `f14` vs `const_rescue_1`:** Within-3 dB `+3.76 pp` (CI `[+2.65, +5.11]`), APL `-1.0135 dB` (CI `[-1.2013, -0.6827]`). Notice `omit39_apl`: `f14=2.3152 dB` vs `ctrl=3.4678 dB` vs `gps=3.5947 dB`.
- **LOSO Minimum across all 4 leave-one-scenario-out folds on `test`:** `loso_gps_3db_min=+3.24 pp`, `loso_ctrl_3db_min=+1.31 pp`, `loso_gps_apl_max=-1.2228 dB`, `loso_ctrl_apl_max=-0.3805 dB`.
- **Power-Aware Ablation (`f14` vs `f11`):** Within-1 dB `+0.74 pp` (CI `[+0.10, +0.99]`), APL `-0.1646 dB` (CI `[-0.2242, -0.0223]`).
- **Exact-Accuracy vs Power-Loss Paradox (`f12` vs `f14`):** On unseen `test`, GPU `PanelMixNet` (`f12`) achieves Top-5 exact `37.46%` vs `19.94%`, yet scores only `73.84%` Within-3 dB and `5.5320 dB` APL vs `f14`'s `84.11%` and `2.8843 dB`.
- **Pre-Registered Secondary Variant (`f15`):** `83.74%` Within-3 dB, `65.37%` Within-1 dB, `2.9659 dB` APL on locked `test`.
