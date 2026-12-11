# Study V3 Prespecified Protocol — Option A Tree/HGB Synthesis & GPU Deep Panel-Equivariant Neural Mixture-of-Beams

Locked on 2026-12-10 before running Families 11–13 (`f11`, `f12`, `f13`) on NVIDIA GeForce RTX 4060 (8.59 GB VRAM) + CPU.

## 1. Guardrails & Isolation
- **Inputs:** Strictly `data/processed/isolated_v1/{train,val}_{s}.npz` (`s in {36, 37, 38, 39}`), verified `results/study_v2_cache/`, verified `swin_comparison_v1` RGB cache, and Stage 44 `baseline_without{s}_unseen.npz` for replay verification. Calibration and final-test partitions remain strictly unopened.
- **Immutability:** Existing artifacts under `beyond64_v1/`, `controls_v1/`, and `study_v2/` remain unmodified. New artifacts live strictly under `results/study_v3/`.
- **Leak-Free Selection & Seeds:** Inner representative config selection uses `cache['inner']` intact-block cross-fits -> `cache['outer']` held scenario. Outer folds train 3 matched deterministic seeds `(218, 42, 7)` and freeze `.json` / `.sha256` / `freeze.json` receipts prior to validation scoring.
- **5-Beam & Warm-Up Invariant:** Exactly 5 unique indices in `0..255` per window; first 8 windows per 187-window sequence (`pos % 187 < 8`) preserve GPS `shift_9`.
- **Standing Robust Reference (`R_0`):** `beyond64_v1/primary` (`87.62067%`, `2.66691 dB`). Also report Top-1 exact, Top-5 exact, Top-5 within-3-dB, mean dB deficit (APL), severe `>10 dB` misses, LOSO deltas, and 4,000-draw paired within-scenario block bootstrap CIs. (Literature protocol distinctions—e.g. 64-beam vs 256-beam or random vs blocked splits—are explicitly preserved.)

## 2. Prespecified Families (`results/study_v3/`)

### Family 11 (`f11_synthesis_hgb_panel_slot`) — Option A Synthesis
- **Action Space:** `15 REL + 8 scenario-balanced anchors + 9 documented 4x64 panel singles` (`32` single candidates $\times 5$ slots) + `9 PAIRS + 4 cross-panel pairs` (`13` pair candidates) = `173` valid substitution options.
- **Models:** Factorized `HistGradientBoostingRegressor` (`max_iter=60, max_depth=4, min_samples_leaf=200, l2=1.0`) + `ExtraTreesRegressor` (`n_estimators=64, min_samples_leaf=400, max_features=0.75`) predicting 5 slot-loss targets and 45 rescue targets with scenario-equal sample weights, plus Stage-1 `P(K64 exclusion)`.
- **6 Configs:** `hgb_panel_bal_lam15`, `hgb_panel_bal_lam20`, `et_panel_bal_lam15`, `blend_hgb_et_lam15`, `blend_hgb_et_lam20`, `blend_gated_g15`.

### Family 12 (`f12_gpu_neural_setcover`) — GPU Deep `PanelMixNet` + Submodular 5-Beam Optimization
- **Architecture:** FiLM-conditioned causal GPS/trajectory context encoder (`33 -> 128 -> 128`) + per-beam `4x64x16` encoder with intra-panel 1D Residual Conv blocks + cross-panel attention + 32-token global Transformer predicting $M=16$ latent beam-usefulness modes $\pi_m(x), P_{m,b}(x)$ and auxiliary normalized deficit $\hat{g}_b(x)$ across all 256 beams. Trained on RTX 4060 (`15` epochs, batch `512`, `AdamW`, BF16 AMP, tempered mixture Bernoulli NLL + marginal BCE + SmoothL1 deficit loss, scenario-equal weights).
- **Decoding:** Exact vectorized 5-step submodular greedy + 1-swap refinement over $U(S \mid x) = 1 - \sum_m \pi_m \prod_{b \in S}(1 - P_{m,b}) - \beta \min_{b \in S} \hat{g}_b$.
- **6 Configs:** `equiv_mix16_swap`, `equiv_mix16_cons`, `dual_mix16_swap`, `dual_mix16_cons`, `dual_mix16_deficit`, `dual_mix16_rgb` (plus mandatory `rgb_shuffled_eval` control).

### Family 13 (`f13_gpu_hybrid_ensemble`) — Hybrid `f11` Tree + `f12` GPU Neural 5-Beam Synthesis
- Combines frozen `f12` 256-beam mixture distributions with frozen `f11` factorized rescue/retention scores across `w_neural in {0.25, 0.50, 0.75}` $\times$ `{submod_blend, shift9_anchored_blend}` (`6` configs), selected strictly on inner pairs and evaluated across seeds `(218, 42, 7)`.

### Family 14 (`f14_power_aware_f11`) — Joint Continuous dB + 3 dB Factorized Slot-Risk Synthesis
- **Objective:** Upgrade `f11_synthesis_hgb_panel_slot` (`90.1121%`, `2.0861 dB`) to jointly optimize continuous dB power saved/lost ($C = 15.0\text{ dB}$ cap) alongside 3 dB survival.
- **Continuous Targets:**
  - Slot dB loss ($5$ targets): $\text{clip}(g_{\text{drop } k}, 0, 15) - \text{clip}(g_{\text{base}}, 0, 15)$
  - Candidate dB rescue ($32$ singles + $13$ pairs = $45$ targets): $\max(0, \text{clip}(g_{\text{base}}, 0, 15) - \text{clip}(g_{\text{cand}}, 0, 15))$ on valid out-of-K64 actions
  - Continuous K64 deficit gate ($1$ target): $\text{clip}(p_{\max} - \max_{b \in K64} p_b, 0, 15)$
- **Models & Joint Utility:** 50/50 factorized `HistGradientBoosting` + `ExtraTrees` with scenario-equal sample weights; $U_{\text{joint}} = (1 - w_{\text{dB}}) U_{\text{bin}} + w_{\text{dB}} U_{\text{dB}}$ where $U_{\text{dB}} = (\hat{\Delta}^{\text{dB}}_{\text{rescue}} - \lambda_{\text{dB}} \hat{\Delta}^{\text{dB}}_{\text{loss}}) / 15.0$.
- **6 Configs (inner-selected by `inner_3db_pct - 2.0 * inner_loss_db`):** `joint_w35_ex15`, `joint_w50_ex15`, `joint_w65_ex15`, `joint_w50_dbgate15`, `joint_w50_dbgate20`, `pure_db_lam15_dbgate15`.
- **Reported Power Metrics:** Within-1 dB success, Within-3 dB success, Average Power Loss (dB) with paired 4,000-draw block-bootstrap 95% CIs vs GPS & F11, severe `>10 dB` outages, Top-1/Top-5 exact, omit-39 deltas, and 173-action hindsight APL ceiling (diagnostic only).
