# Study V4 Summary — Bounded 3-Family Refinement (`f15`, `f16`) & Automatic 2-Miss Stop

Date: 2026-12-11  
Workspace: `D:\DeepSenseV2V`  
Protocol: [paper/STUDY_V4_POWER_CAP3.md](../../paper/STUDY_V4_POWER_CAP3.md) | Ledger: [v4_ledger.csv](v4_ledger.csv)

**Stop Rule Decision:** **Stopped automatically after 2 consecutive misses (`f15` and `f16`); `f17_gpu_anchored_residual_net` was intentionally skipped per the prespecified stopping rule.** Calibration and final-test partitions remain strictly untouched.

---

## 1. Prespecified Improvement Bar vs Standing Champion `f14`
`f14_power_aware_f11`: `90.5024%` within-3 dB, `66.5809%` within-1 dB, `1.9549 dB` APL, `5.14%` severe `>10 dB` misses, `1.7628 dB` omit-39 APL.

A family qualified as a **WIN** only if it lowered APL by $\ge 0.08\text{ dB}$ (with `3 dB >= f14 - 0.01 pp` and strictly negative 95% block CI vs `f14`) OR raised `3 dB` by $\ge +0.20\text{ pp}$ (with `APL <= f14 + 0.01 dB` and strictly positive 95% CI vs `f14`), while keeping all 4 LOSO checks positive.

| Step | Family | Top-1 | Top-5 Exact | Within-1 dB | Within-3 dB | APL (dB) | Severe >10 dB | $\Delta$ 3dB vs F14 | $\Delta$ APL vs F14 [95% CI] | Omit-39 APL | Verdict |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| Ref | `f14_power_aware_f11` | 8.61% | 20.63% | 66.58% | **90.50%** | **1.9549** | **5.14%** | 0.00 pp | 0.000 dB | **1.7628** | **Standing Champion** |
| 1 | `f15_power_anchors_multihorizon` | **8.62%** | **20.74%** | **67.81%** | **90.56%** | **1.9502** | 5.16% | +0.0529 pp | -0.0046 [-0.042, +0.045] | 1.7663 | **MISS** (miss #1) |
| 2 | `f16_exact_set_db_huber` | 8.33% | 20.35% | 66.27% | 89.89% | 2.0449 | 5.66% | -0.6079 pp | +0.0900 [+0.034, +0.120] | 1.8180 | **MISS** (miss #2) |
| 3 | `f17_gpu_anchored_residual_net` | — | — | — | — | — | — | — | — | — | **SKIPPED (2-miss stop)** |

---

## 2. Scientific Findings & Why Search Stopped Here

1. **Plateau Confirmed (`f15` vs `f14`):**
   - Power-weighted anchor mining + causal multi-horizon features (`33` dims) raised within-1 dB peak power from `66.58%` to **`67.81%`** (`+1.23 pp`, 95% CI `[+0.006, +1.921]`), lowered seed std on `3 dB` down to `±0.036%`, and nudged `3 dB` to `90.56%` and APL to `1.9502 dB`.
   - However, the `APL` difference (`-0.0046 dB`, CI `[-0.042, +0.045]`) and `3 dB` difference (`+0.0529 pp`, CI `[-0.048, +0.149]`) show that `3 dB` link survival and average power loss have plateaued at `~90.5% / ~1.95 dB` within this 173-action GPS-anchored design. Notice inner CV also rejected causal EMA smoothing in all 4 folds (`ema100`).
2. **Deeper Boosting / Direct 173-Target Regression Overfit Slightly (`f16`):**
   - Increasing HGB capacity (`max_iter=120, max_depth=5, leaf=150`) and switching to L1 (`absolute_error`) / exact 173-target trees degraded validation performance back to `89.89%` / `2.0449 dB` (`+0.090 dB` worse than `f14`, CI `[+0.034, +0.120]`), confirming that `f14`'s shallow regularized factorized learners (`depth=4, leaf=200` HGB + `leaf=400` ET) sit right at the bias-variance optimum for 4-scenario blocked transfer.
3. **Final Locked Validation Champion:**
   - **`f14_power_aware_f11`** (`90.5024%` within-3 dB, `1.9549 dB` APL, `5.14%` severe misses, `PASS` on all robustness criteria) — with `f15` (`67.81%` within-1 dB, `90.56%` within-3 dB, `1.9502 dB` APL) noted as a statistically tied variant.

---

## 3. Verification
All **21 unit and replay tests** across `test_beyond64` (2), `test_trajectory_v1` (3), `test_selective_rgb` (2), `test_study_v2` (5), `test_study_v3` (5), and `test_study_v4` (4 ran, 1 intentionally skipped for unexecuted `f17`) verify SHA-256 freezes, 5 unique beams, warm-up invariants, and Stage 44 profile replay.
