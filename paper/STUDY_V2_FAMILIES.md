# Study V2 Prespecified Protocol — Mandatory Audit, Simple Controls, and 10 Experiment Families

Locked before executing any Study V2 experiment. Generated under `d:\DeepSenseV2V\antigravity.md` with user authorization to execute **10 experiment families** before stopping to ask the user for next steps.

## 1. Scientific Guardrails
- **Inputs:** Exclusively `data/processed/isolated_v1/{train,val}_{s}.npz` (`s in {36,37,38,39}`) with verified `.sha256` sidecars, verified `data/processed/swin_comparison_v1/s{s}.npy` (Family 5 RGB only), and `results/conservative_v1/stage44/baseline_without{s}_unseen.npz` for independent replay verification. Calibration and final-test partitions stay strictly untouched.
- **Immutability:** Never modify or overwrite `results/beyond64_v1/`, `results/trajectory_v1/`, `results/selective_rgb_v1/`, `results/temporal_rgb_v1/`, `results/context_ablation_v1/`, or any existing frozen artifacts.
- **Cross-Validation & Zero Leakage:**
  - Four outer LOSO folds (`holdout in {36, 37, 38, 39}`): all fitting, anchor mining, scaling, normalization, threshold selection, and representative config choice use the 3 training scenarios only.
  - Inner selection per outer fold uses the 3 inner transfer sub-folds (`pair = (u, v) -> held = w`). Every inner model fits on an **intact-block cross-fitted** bundle of `(u, v)` (`blocks` mapped round-robin to 3 intact block-groups, zero block splitting) and evaluates on the outer-pair cross-fitted prediction of `w`.
- **Budget & Invariants:** Exactly 5 unique beam indices in `0..255` per window. Warm-up windows (`pos % 187 < 8`) preserve GPS `shift_9` unless explicitly flagged in an ablation control (`const_rescue_1_allwin`).
- **Evaluation Metrics:** Equal-scenario macro within-3-dB success (%), per-scenario rates (`36, 37, 38, 39`), mean dB deficit, severe misses (`gap > 10.0 dB`, %), gains/losses vs `gps`, K64 exclusions (`1949`) and rescues, fallback rate (`%`), 1-beam and 2-beam substitution counts, Leave-One-Scenario-Out (LOSO) deltas vs `gps` and standing reference `R`, and paired 4,000 within-scenario block bootstrap ranges (seed `218`).
- **Seeds:** Stochastic families run matched seeds `(218, 42, 7)`. Representative config is chosen per outer fold using training-only inner-fold mean macro within-3-dB success (tie-break: lowest inner mean dB deficit, lowest config index).

## 2. Operational Stop/Update Thresholds
- **Baseline GPS Reference (`shift_9`):** `84.80455770680683%` macro, `4.596701278236173` dB deficit.
- **Initial Standing Robust Reference (`R_0 = beyond64_v1/primary`):** `87.6206742123697%` macro (`36: 88.15890%`, `37: 98.31345%`, `38: 86.15567%`, `39: 77.85467%`), `2.6669062792768687` dB deficit.
- **Exploratory High Score Reference (`beyond64_v1/fixed`):** `89.35877175496552%`.
- **Operational Pass Rule (evaluated on locked seed-mean representative vs `R`):**
  1. `macro - R.macro >= +0.20` pp
  2. Improves at least `3` of `4` scenarios vs `R`
  3. Positive macro delta under ALL 4 leave-one-scenario-out omissions vs `R` (`LOSO_min > 0`)
  4. Mean dB deficit increases by at most `0.10` dB (`loss_db - R.loss_db <= +0.10` dB)
  On PASS: update `R` to the new representative and reset `consecutive_misses = 0`. On MISS: keep `R` and increment `consecutive_misses`.
  *Override:* Per user directive, execute all **10 families** below regardless of intermediate consecutive misses, while faithfully recording operational pass/miss status at every family.

## 3. Mandatory Audit & Controls (Zero Family Slots)
- **Audit (`results/audit_beyond64_v1/`):** Codebook panel/boundary wrapping, power scale/clipping/ties/duplicates/continuity, beam 32/33 empirical distributions vs neighbors across scenarios/blocks, concentration of archived `beyond64_v1` arms, label-free inference & Stage 44 replay verification.
- **Simple Controls (`results/controls_v1/`):** `gps_unchanged`, `const_rescue_1` (outside K64, post-warmup), `const_rescue_1_any` (outside base, post-warmup), `const_rescue_1_allwin`, `const_rescue_2`, `fixed_5_nogps`, `fixed_rel_offset`, `fixed_rel_pair`.

## 4. Ten Prespecified Experiment Families (`results/study_v2/`)
1. **`f01_context_switch`:** Cross-fitted ExtraTrees meta-switch over `{GPS, relative, fixed}` (`leaf in {300, 700}` × `margin in {0.005, 0.015, 0.030}`).
2. **`f02_balanced_anchors`:** Scenario-balanced, block-balanced, block-capped (`<=15%`), and scenario-roundrobin anchor pools (`margin in {0.005, 0.015}`), plus drop-dominant-block sensitivity check.
3. **`f03_slot_risk`:** Decomposed slot coverage-loss risk (`5` targets) and candidate rescue benefit (`32` targets): score `p_rescue - lambda * p_loss > tau` (`lambda in {1.0, 1.5, 2.5}` × `tau in {0.005, 0.020}`).
4. **`f04_panel_candidates`:** Documented `4 x 64` panel-indexed candidates (same pos, mirror `63 - pos`, centers `32`, grid `{8,20,32,44,56}`, cross-panel pairs, circular fallback, scenario-balanced anchors; 6 configs).
5. **`f05_rgb_beyond64`:** Causal 9-frame temporal/static RGB descriptors (`src.temporal_rgb.visual`) in `{relative_only, primary_all}` × `{temporal_both, temporal_plus_static, rgb_gate}` alongside matched GPS-only, eval-shuffled RGB, and train-permuted RGB controls.
6. **`f06_weighted_asymmetric`:** `{scenario_equal, block_equal}` sample weights with asymmetric loss penalty `gain - lambda * loss` (`lambda in {1.0, 2.0, 3.0}`, margin `0.005`).
7. **`f07_power_deficit`:** Continuous power utility objectives: soft-margin sigmoid (`T=1.0, 2.0`), clipped dB regret improvement (`cap=10, 15 dB`), and 50/50 hybrid binary+dB utility (`all` and `relative`; 6 configs).
8. **`f08_model_classes`:** Diverse estimator families on scenario-balanced features: `RandomForestRegressor`, depth-12 `ExtraTreesRegressor`, quadratic `Ridge(alpha=100)`, PyTorch `MLP(128, 64)`, factorized `HistGradientBoostingRegressor`, and `ET+Ridge` blend (6 configs).
9. **`f09_exclusion_gated`:** Two-stage conservative controller: P(K64 exclusion) > `gamma in {0.08, 0.15, 0.25}` gate × `{relative_only, rel + scenario-balanced anchors}` (6 configs).
10. **`f10_causal_multihorizon_ema`:** Strictly causal multi-horizon kinematics (`0.8s, 1.6s, 2.4s` with `1.6s` fallback for `8 <= pos < 16`, causal rolling shift volatility) + sequence-reset causal EMA gain smoothing (`alpha in {1.0, 0.5, 0.25}` × `{relative_only, rel + scenario-balanced anchors}`).
