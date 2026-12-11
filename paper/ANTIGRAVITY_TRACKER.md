# Antigravity Research Tracker — DeepSenseV2V (Studies V2–V4)

Updated: 2026-12-11. Workspace: `D:\DeepSenseV2V`.
Protocols: [STUDY_V2_FAMILIES.md](STUDY_V2_FAMILIES.md) (`0ddd1ce5ba8e3080`), [STUDY_V3_GPU_SYNTHESIS.md](STUDY_V3_GPU_SYNTHESIS.md), [STUDY_V4_POWER_CAP3.md](STUDY_V4_POWER_CAP3.md), [LOCKED_EVAL_PROTOCOL_V1.md](LOCKED_EVAL_PROTOCOL_V1.md)  
Optimization stopped cleanly under Study V4's 2-miss rule after Family 16 (`f17` skipped). **One-shot locked evaluation on held-out `calib` (14,025 windows / 11 blocks) and `test` (19,631 windows / 13 blocks) is COMPLETE (`f14` confirmed #1: Test `84.11%` Within-3 dB, `2.884 dB` APL).**

## 1. Environment & Baseline Verification
- **Git HEAD at start:** `ee9b805` (remote: `https://github.com/moazzem-hossain-majumder/DeepSenseV2V`)
- **Python / Hardware:** Python `3.11.9`, NumPy `2.4.6`, Pandas `3.0.3`, scikit-learn `1.9.0`, joblib `1.5.3`, PyTorch `2.5.1+cu121`, GPU `NVIDIA GeForce RTX 4060` (`8.59 GB` VRAM, BF16).
- **All 28 Runnable Verification Tests Passed Across 8 Suites (+1 intentional skip for unexecuted F17):** `test_beyond64` (2 OK), `test_trajectory_v1` (3 OK), `test_selective_rgb` (2 OK), `test_study_v2` (5 OK), `test_study_v3` (5 OK), `test_study_v4` (4 OK + 1 skipped), `test_locked_eval_v1` (3 OK), `test_paper_assets` (4 OK).
- **Initial Standing Robust Reference (`R_0 = beyond64_v1/primary`):** `87.62067%`, deficit `2.66691 dB`.
- **Previous Champion (`R_1 = f11_synthesis_hgb_panel_slot`):** `90.11209%`, deficit `2.08613 dB` (`PASS`).
- **Final Validated Champion (`R_2 = f14_power_aware_f11`):** **`90.50235%`** (`66.5809%` within-1 dB), deficit **`1.95486 dB`** (**Operational PASS**).

## 2. Operational Progress & 13-Family Ledger

| Stage / Family | Hypothesis Summary | Representative Configs | Macro (%) | $\Delta$ vs GPS (pp) | $\Delta$ vs $R_0$ (pp) | Omit-39 $\Delta$ vs GPS | LOSO Min vs $R_0$ | Loss (dB) | Verdict & Elapsed | Total |
|---|---|---|---|---:|---:|---:|---:|---:|---|---:|
| `audit_beyond64_v1` | Codebook, wrap, power quality, beam 32/33 concentration & replay | Verified Stage 44 | 84.8046 | 0.0000 | -2.8161 | 0.0000 | -3.8302 | 4.5967 | Audit OK (`13s`) | 0 |
| `controls_v1` (`const_rescue_1`) | Single constant `(beam, slot)` outside K64 post-warmup | `(161,4)x3 / (33,4)` | 90.4926 | +5.6880 | +2.8719 | -0.8043 | -2.4725 | 2.7960 | Simple Control (`39s`) | 0 |
| `f01_context_switch` | Meta-switch over `{GPS, relative, fixed}` | `leaf700/300_m003` | 86.7304 | +1.9259 | -0.8903 | +1.6661 | -1.2624 | 2.8861 | MISS (`147.4s`) | 1 |
| `f02_balanced_anchors` | Scenario/block-balanced anchor pools | `scen_bal_m015 / scen_rr_m005` | 86.8547 | +2.0501 | -0.7660 | +1.8527 | -1.1600 | 2.7619 | MISS (`148.0s`) | 2 |
| `f03_slot_risk` | Slot unique-coverage-loss risk vs rescue benefit | `lam10..25_t0005..002` | 88.7893 | +3.9848 | +1.1687 | +1.1433 | -0.5249 | 2.6616 | MISS (`54.7s`) | 3 |
| `f04_panel_candidates` | Documented `4x64` panel-aware + circular candidates | `panel_sm_pairs / bal / circ` | 88.0267 | +3.2222 | +0.4060 | **+3.4434** | -0.7955 | 2.3268 | MISS (`120.2s`) | 4 |
| `f05_rgb_beyond64` | Causal 9-frame RGB beyond-K64 + matched controls | `rel/all_rgb_gate` | 87.0043 | +2.1997 | -0.6164 | +1.9858 | -1.0364 | 2.6887 | MISS (`390.8s`) | 5 |
| `f06_weighted_asymmetric` | Scenario/block weighting + asymmetric penalty | `scen_eq_lam1 / lam2` | 88.0424 | +3.2379 | +0.4218 | +0.4830 | -1.1852 | 2.7304 | MISS (`154.1s`) | 6 |
| `f07_power_deficit` | Soft-margin & clipped dB power-deficit targets | `hybrid_rel / cap10 / hybrid_all` | 86.4978 | +1.6932 | -1.1229 | +1.2405 | -1.5406 | 2.7101 | MISS (`133.5s`) | 7 |
| `f08_model_classes` | RF, depth-12 ET, Ridge, MLP, factorized HGB, blend | `rf / hgb_factorized / et_d12` | 88.4726 | +3.6680 | +0.8519 | +0.9237 | -0.7445 | 2.1989 | MISS (`728.9s`) | 8 |
| `f09_exclusion_gated` | Two-stage `P(K64 exclusion) > gamma` conservative rescue | `g25_rel / g25_rel_bal` | 87.8126 | +3.0080 | +0.1919 | +3.0775 | -1.0711 | 2.4852 | MISS (`81.5s`) | 9 |
| `f10_causal_multihorizon_ema` | Causal multi-horizon kinematics + sequence EMA | `ema100_rel / ema100_rel_bal` | 87.8034 | +2.9989 | +0.1828 | +3.0129 | -1.1593 | 2.4335 | MISS (`79.9s`) | 10 |
| **`f11_synthesis_hgb_panel_slot`** | **Option A: HGB+ET + `4x64` panel + slot-risk + excl. gate** | **`blend_gated_g15` (all 4 folds)** | **90.1121** | **+5.3075** | **+2.4914** | **+1.9388** | **+0.2706** | **2.0861** | **PASS** (`1681.6s`) | 11 |
| `f12_gpu_neural_setcover` | GPU `PanelMixNet` ($M=16$) + submodular 5-beam set-cover | `equiv_cons / dual_cons / dual_rgb` | 81.7961 | -3.0085 | -5.8246 | -6.5698 | -8.2380 | 3.5672 | MISS (`2506.4s`, `41.47%` Top-5 exact) | 12 |
| `f13_gpu_hybrid_ensemble` | Hybrid frozen `f11` + `f12` utility ensemble | `shift9_w25` (all 4 folds) | 88.3108 | +3.5063 | +0.6902 | -0.1168 | -1.7850 | 2.1265 | MISS (`78.5s`) | 13 |
| **`f14_power_aware_f11`** | **Joint continuous dB (15dB cap) + 3dB slot-risk `f11` upgrade** | **`joint_w65_ex15 / pure_db / joint_w35`** | **90.5024** | **+5.6978** | **+2.8817** | **+2.0537** | **+0.3855** | **1.9549** | **PASS** (`518.6s`) | 14 |
| `f15_power_anchors_multihorizon` | Power anchors + 33-dim causal multi-horizon + EMA | `pw_w65_ex15_ema100 x2 / w50 x2` | 90.5552 | +5.7507 | +2.9345 | +2.1033 | +0.4350 | 1.9502 | V4 **MISS #1** (`+67.81%` 1dB, `2730.2s`) | 15 |
| `f16_exact_set_db_huber` | Exact 173-target 5-beam utility + deeper sq/L1 HGB | `deep_sq / deep_blend / deep_l1 / et_1db` | 89.8944 | +5.0899 | +2.2738 | +1.8688 | +0.2006 | 2.0449 | V4 **MISS #2 — AUTO-STOP** (`1174.1s`) | 16 |
| `f17_gpu_anchored_residual_net` | Conditional GPU 173-action residual net | — | — | — | — | — | — | — | **SKIPPED (2-miss stop)** | — |

## 3. Evidence Paths
- Audit & Controls: [results/audit_beyond64_v1/README.md](../results/audit_beyond64_v1/README.md), [results/controls_v1/README.md](../results/controls_v1/README.md)
- Study V2 (10 Families): [results/study_v2/STUDY_V2_SUMMARY.md](../results/study_v2/STUDY_V2_SUMMARY.md), [results/study_v2/family_ledger.csv](../results/study_v2/family_ledger.csv)
- Study V3 (Option A, GPU, F14 Champion): [results/study_v3/STUDY_V3_SUMMARY.md](../results/study_v3/STUDY_V3_SUMMARY.md), [results/study_v3/comparison_metrics.csv](../results/study_v3/comparison_metrics.csv)
- Study V4 (Bounded Stop Study F15–F16): [results/study_v4/STUDY_V4_SUMMARY.md](../results/study_v4/STUDY_V4_SUMMARY.md), [results/study_v4/v4_ledger.csv](../results/study_v4/v4_ledger.csv)
- Locked One-Shot Confirmatory Eval (`calib` + `test`): [results/locked_eval_v1/LOCKED_EVAL_REPORT.md](../results/locked_eval_v1/LOCKED_EVAL_REPORT.md), [results/locked_eval_v1/combined_val_calib_test.csv](../results/locked_eval_v1/combined_val_calib_test.csv)
- Closeout & IEEE TVT Author Package: [FINAL_CLOSEOUT_REPORT.md](../FINAL_CLOSEOUT_REPORT.md), [FINAL_DECISION_MEMO.md](FINAL_DECISION_MEMO.md), [TVT/AUTHOR_EVIDENCE_BRIEF.md](TVT/AUTHOR_EVIDENCE_BRIEF.md), [TVT/author_template.tex](TVT/author_template.tex)
