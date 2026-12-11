# Final Scientific Decision Memo — DeepSenseV2V

**Date:** 2026-12-11  
**Frozen Confirmatory Champion:** `f14_power_aware_f11` (`results/study_v3/f14_power_aware_f11/`)  
**Protocol:** [LOCKED_EVAL_PROTOCOL_V1.md](LOCKED_EVAL_PROTOCOL_V1.md) | **Locked Evidence:** [combined_val_calib_test.csv](../results/locked_eval_v1/combined_val_calib_test.csv)

---

## 1. Champion Selection & Why Optimization Stopped

- Across 16 prespecified experiment families (`f01..f16`, totaling over 7,000 CPU/GPU training fits across 4 outer scenarios and 3 matched seeds), `f14_power_aware_f11` was selected strictly from cross-fitted inner training folds and development validation as the best power-aware architecture:
  - Validation (`16,643` windows / `11` blocks): **90.50%** within-3 dB, **66.58%** within-1 dB, **1.9549 dB** APL (`-2.642 dB` vs GPS), **5.14%** severe `>10 dB` outages.
- In Study V4 (`f15`, `f16`, stopped early per 2-miss rule, skipping `f17`):
  - `f15` tied `f14` on link survival (`90.56%`, CI `[-0.048, +0.149]`) and APL (`1.9502 dB`, CI `[-0.042, +0.045]`) while raising 1 dB peak accuracy (`67.81%`).
  - `f16` (deeper boosting / L1) slightly overfit (`89.89%`, `2.0449 dB`).
- Stopping optimization prevented validation overfitting on the repeatedly explored 11 validation blocks and protected the zero-leakage locked test split for a single confirmatory evaluation.

---

## 2. Locked Confirmatory Evidence (`calib` and `test`)

All checkpoints remained frozen prior to exporting or reading `calib` (`14,025` windows / `11` blocks) and `test` (`19,631` windows / `13` blocks):

1. **Out-of-Sample Generalization Confirmed for `f14_power_aware_f11`:**
   - **Held-out `calib`:** **93.94%** within-3 dB, **78.30%** within-1 dB, **1.3902 dB** APL (`-1.515 dB` vs GPS, 95% CI `[-2.446, -0.184]`), `3.96%` severe `>10 dB` misses.
   - **Locked `test`:** **84.11%** within-3 dB (`+4.47 pp` vs GPS CI `[+2.18, +5.94]`; `+3.76 pp` vs `const_rescue_1` CI `[+2.65, +5.11]`), **2.8843 dB** APL (`-1.573 dB` vs GPS CI `[-1.875, -0.786]`; `-1.014 dB` vs `const_rescue_1` CI `[-1.201, -0.683]`), **65.73%** within-1 dB, `9.80%` severe `>10 dB` misses.
   - On unseen `test`, `f14` outperformed every deployed alternative including `f15` (`83.74%` / `2.9659 dB`), validating the Study V4 choice not to overturn `f14`.
2. **Simple Control Artifact Confirmed (`const_rescue_1` vs `f14`):**
   - Although `const_rescue_1` artificially matched macro averages on `val` (`90.49%`) and `calib` (`93.98%`) due to Scenario 39 beam-32/33 concentration, on unseen `test` it fell back to `80.35%` / `3.8979 dB` (CI vs GPS crossed zero on both 3 dB and APL), whereas `f14` achieved strictly positive leave-one-scenario-out improvements across all 4 folds (`loso_gps_3db_min = +3.24 pp`, `loso_ctrl_3db_min = +1.31 pp`).
3. **Power-Aware Ablation Confirmed (`f14` vs `f11`):**
   - Adding continuous capped-15 dB targets on identical architectures and anchors improved APL on both `val` (`-0.131 dB`, CI `[-0.178, -0.044]`) and `test` (`-0.165 dB`, CI `[-0.224, -0.022]`) and improved within-1 dB accuracy (`+0.52 pp` val; `+0.74 pp` test, CI `[+0.10, +0.99]`).
4. **Exact-Accuracy vs Signal-Power Paradox Confirmed (`f12` and `geometry` vs `f14`):**
   - `f12` GPU `PanelMixNet` nearly doubled Top-5 exact accuracy on `test` (`37.46%` vs `19.94%`), and `geometry_contiguous` scored `51.37%` Top-5 exact, yet both lost far more communication power (`5.532 dB` APL / `73.84%` 3 dB for `f12`; `5.189 dB` APL / `72.94%` 3 dB for `geometry`) than `f14` (`2.884 dB` / `84.11%`).

---

## 3. Scope, Limitations, and Honest Framing

- All validation-through-test accuracies decrease on `test` (`90.50% -> 84.11%`) because unseen test drives contain harder Scenarios 38 (`66.39%`) and 39 (`76.84%`) sequences than validation/calibration; reporting this drop transparently strengthens scientific credibility.
- Paired block CIs operate over only 11 (`val`), 11 (`calib`), and 13 (`test`) independent recording blocks across four US DeepSense scenarios (2–4 blocks per scenario).
- Received-power shortfalls measure offline best-of-five beam potential rather than live closed-loop link throughput, switching latency, or real radio feedback cost.
- Synchronized RGB features (`f05`) showed no causal gain beyond GPS kinematics on these scenarios, so the paper should avoid claiming positive visual fusion superiority.
