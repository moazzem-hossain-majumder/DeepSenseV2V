# Study V4 Prespecified Protocol — Bounded 3-Family Power & Accuracy Refinement (`f15`, `f16`, `f17`)

Locked on 2026-12-11 before running Families 15–17. Calibration and final-test partitions remain strictly unopened.

## 1. Significant Improvement Bar & Automatic 2-Miss Stop Rule
Starting Standing Champion `C_0 = f14_power_aware_f11` (`90.50235%` within-3 dB, `66.58092%` within-1 dB, `1.95486 dB` APL, `5.14267%` severe >10 dB misses, `1.76283 dB` omit-39 APL).

A candidate family counts as a **WIN** over current standing champion `C` only if **all three** hold on its 3-seed `(218, 42, 7)` mean:
1. Either **(a)** `apl_db - C.apl_db <= -0.08` dB AND `hit_3db >= C.hit_3db - 0.01` pp, **or (b)** `hit_3db - C.hit_3db >= +0.20` pp AND `apl_db <= C.apl_db + 0.01` dB.
2. **Paired 4,000-draw within-scenario block-bootstrap 95% CI directly vs `C`** excludes zero favorably on the qualifying metric (`apl_C_hi < 0.0` for (a) or `d3_C_lo > 0.0` for (b)).
3. **All 4 Leave-One-Scenario-Out checks remain positive:** `loso_gps_min > 0`, `loso_ref_min > 0` (vs `beyond64_primary`), AND `omit39_apl_db <= C.omit39_apl_db + 0.02`.

**Stop Rule:** On WIN, update `C` and reset `consecutive_misses_v4 = 0`. On MISS, increment `consecutive_misses_v4 += 1`. **Stop immediately when `consecutive_misses_v4 >= 2` OR after 3 families (`f17`), whichever comes first.**

## 2. Three Prespecified Candidate Families (`results/study_v4/`)

### Family 15 (`f15_power_anchors_multihorizon`)
- **Features:** `33` strictly causal features (`26` `features_b64` + `7` `causal_multihorizon_features`).
- **Anchors:** `mine_power_anchors` selecting 8 anchors greedily by scenario-balanced **capped dB rescued** (`max(0, clip(gap_K64, 0, 15) - clip(gap_b, 0, 15))`).
- **Models & Smoothing:** Parallelized factorized HGB (`max_iter=60, d=4, leaf=200, l2=1.0`) + multi-output ET (`64, leaf=400`) on binary + continuous 15-dB-capped slot-loss/rescue targets, plus causal sequence-reset EMA over joint score matrices (`alpha in {1.0, 0.70, 0.45}`).
- **6 Configs:** `pw_w50_ex15_ema100`, `pw_w65_ex15_ema100`, `pw_w65_ex15_ema070`, `pw_w65_ex15_ema045`, `pw_w65_db15_ema070`, `pw_w80_ex15_ema070`.

### Family 16 (`f16_exact_set_db_huber`)
- **Targets:** Exact joint 5-beam set utility over all `173` candidate actions (no additive `rescue - loss` approximation): `y_exact = (1 - w_db)*(hit3_a - hit3_base) + w_db*(clip(gap_base,0,15) - clip(gap_a,0,15))/15` (plus a `+0.15*(hit1_a - hit1_base)` 1-dB variant).
- **Models:** Higher-capacity `ExtraTreesRegressor(n_estimators=128, max_depth=14, min_samples_leaf=250, max_features=0.75)` directly on 173 targets + deeper regularized factorized `HistGradientBoostingRegressor(max_iter=120, max_depth=5, min_samples_leaf=150, l2_regularization=5.0, learning_rate=0.06)` in squared-error and `absolute_error` (L1 heavy-tail) variants + blends.
- **6 Configs:** `exact_et128_w65_ex15`, `exact_et128_1db_ex15`, `deep_hgb_sq_ex15`, `deep_hgb_sq_ex12`, `deep_hgb_l1_ex15`, `deep_blend_dbgate15`.

### Family 17 (`f17_gpu_anchored_residual_net`) — Conditional (skipped if `f15` & `f16` both miss)
- **GPU Architecture (RTX 4060, BF16 AMP):** `AnchoredResNet173` on 33 standardized causal features (`33 -> 256 -> 256 -> 256` with LayerNorm, GELU, Dropout 0.25, training Gaussian noise `std=0.03`, AdamW `wd=3e-2`, 25 epochs) predicting exact 173-action continuous dB + 3 dB gain + Stage-1 gates, evaluated standalone and blended with frozen standing champion tree utility.
- **6 Configs:** `gpu_res_ex15_m005`, `gpu_res_ex15_m015`, `gpu_res_db15_m005`, `blend_gpu30_c_ex15`, `blend_gpu50_c_ex15`, `blend_gpu30_c_ema070`.
