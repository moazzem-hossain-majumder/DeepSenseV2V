# DeepSenseV2V — Power-Aware 5-Beam V2V Forecasting & Shortlist Rescue (Scenarios 36–39)

> **Suggested GitHub Description:** *Power-aware 5-beam V2V mmWave forecasting and cross-panel candidate-rescue research on DeepSense 6G Scenarios 36–39 (256-beam codebook, trajectory-block isolation, one-shot locked test, and reproducible CI).*  
> **Suggested GitHub Topics:** `mmwave`, `v2v`, `beam-prediction`, `deepsense-6g`, `vehicular-communications`, `ieee-tvt`, `power-aware`, `reproducible-research`

---

## 1. Research Problem

Exhaustive 60 GHz beamforming over a 256-beam (`4 × 64`-panel) vehicle-to-vehicle (V2V) codebook (`25.6 ms` at an analytical `100 us/probe`) violates a `20 ms` MAC frame budget and approaches worst-case directional beam-alignment dwell (`29.1–174.5 ms`). Predicting a **5-beam probe shortlist** (`0.5 ms` analytical sweep, `2.5%` frame overhead) `+500 ms` ahead mitigates this probing bottleneck—**but only if the shortlist preserves high received power rather than maximizing exact beam-index classification accuracy**.

On real-world V2V drives across **DeepSense 6G Scenarios 36–39** (`104,903` aligned windows across `76` contiguous recording blocks), exact-beam geometry and neural classification models suffer a severe **exact-accuracy vs. received-power paradox** (`tab1`, `fig2`): analytic LoS geometry achieves **`51.37%` Top-5 exact accuracy** on the locked test set yet yields only **`72.94%` Within-3 dB survival** and **`5.1894 dB` Average Power Loss (APL)**, largely because **`3,193 / 19,631` test windows** have every beam in the contiguous 64-beam GPS window miss the global 256-beam peak by `> 3 dB` (**candidate exclusion**).

---

## 2. Research Contributions

Based strictly on frozen confirmatory evidence (`results/locked_eval_v1/combined_val_calib_test.csv`) and prior-art auditing (`AUDIT/PRIOR_ART_AND_NOVELTY_MATRIX.md`):

1. **Empirical Quantification of the Exact-Accuracy vs. Power-Utility Paradox on 256-Beam V2V:** Under matched block-isolated splits, optimizing exact Top-5 beam probability (LoS geometry `51.37%` exact; GPU `PanelMixNet` `f12` `37.46%` exact) worsens received-power utility (`5.189 dB` and `5.532 dB` APL) compared with causal power-aware shortlist substitution (`f14`: `19.94%` exact, **`84.11%` Within-3 dB**, **`2.8843 dB` APL**).
2. **Candidate Exclusion vs. Ranking Decomposition Under Fixed `K = 5` Budget:** Separates out-of-window exclusion failures (`3,193` test windows outside the 64-beam GPS window) from within-window ranking, enabling selective 1-slot (`160` swaps) and 2-slot (`13` pair swaps) cross-panel/anchor rescue inside a **173-action** discrete modification space.
3. **Factorized Regret-Rescue Supervision (`f14_power_aware_f11`):** Predicts continuous capped (`15 dB`) marginal slot loss and candidate rescue gain blended (`50/50`) with binary (`3 dB`) outage indicators and an out-of-window exclusion gate (`~74.91%` safe GPS fallback), confirmed on an untouched locked test set across `13` recording blocks and all `13/13` Leave-One-Block-Out (LOBO) folds.
4. **Full Reproducible Audit Infrastructure:** Provides zero-overlap 4-split identity checks, per-block (`13` blocks) + `13`-fold LOBO + `2^13` exact permutation sensitivity audits, physical-layer coherence-time corrections (`T_c = 83.3 us` vs spatial beam dwell), and green clean-checkout public CI.

*(Scope Note: We explicitly do **not** claim GPS+RGB fusion novelty—our matched camera controls showed inconsistent/negative excluded-scenario utility—nor do we claim external unseen-city generalization beyond DeepSense 6G Scenarios 36–39.)*

---

## 3. Methodology

`f14_power_aware_f11` upgrades the binary shortlist-rescue framework (`f11`) by replacing 0/1 outage targets with **continuous capped (`15 dB`) regret and rescue-gain targets** (`src/study_v3_f14_power.py`):
- **Base Shortlist (`gps_shift9`):** Causal 5-frame GPS trajectory ranking with panel-index `shift_9` calibration produces the default 5-beam shortlist `base` inside a 64-beam candidate window `order`.
- **173-Action Structured Cross-Panel Modification Space (`f11_build_action_sets`):** Constructs `160` single-slot swaps (`5` base slots × [`15` cross-panel relative offsets + `8` empirical anchors mined on training folds + `9` symmetric across-panel mirror positions]) plus `13` two-slot symmetric cross-panel pair swaps.
- **Factorized Marginal Utility Heads:** Five `HistGradientBoostingRegressor` models + vectorized `ExtraTreesRegressor` ensembles (3 seeds `{218, 42, 7}`) estimate `(a)` binary 3 dB `slot_loss` / `resc_gain` (`f11` component) and `(b)` capped `15 dB` `slot_loss_db` / `resc_gain_db` (`f14` component), blended equally (`w_db = 0.50`, `lam = 1.5`).
- **Confidence-Gated Safe Fallback (`ex > 0.15`):** Windows with predicted exclusion probability `P(excl | x) <= 0.15` (and all sequence warm-up positions `< 8`) fall back cleanly to `gps_shift9` (`~74.91%` of locked test windows), limiting active rescue to uncertain cross-panel windows (`~25.09%`, achieving `995.3` rescues vs only `120.0` losses on test).

---

## 4. Dataset Description & Attribution

- **Source Platform:** **DeepSense 6G V2V Testbed** (real-world US vehicular 60 GHz measurements, Alkhateeb *et al.*, *IEEE ComMag* 2023; Morais *et al.*, *IEEE TVT* 2025, `Scenarios 36, 37, 38, 39` — `4 × 64 = 256` beam indices). **Not** collected in Bangladesh.
- **Strict Zero-Overlap 4-Split Block Isolation** (verified in [`results/final_audit/split_identity_verification.csv`](results/final_audit/split_identity_verification.csv)):

| Scenario | Train Win (Blk) | Val Win (Blk) | Calib Win (Blk) | Locked Test Win (Blk) | Max Overlap (Blk / Seq / Input / Target Rows) |
|---|---:|---:|---:|---:|---:|
| **S36** | 8,789 (10) | 5,236 (3) | 3,179 (3) | 5,983 (3) | `0 / 0 / 0 / 0` |
| **S37** | 17,017 (10) | 4,862 (3) | 2,805 (3) | 4,300 (3) | `0 / 0 / 0 / 0` |
| **S38** | 21,318 (13) | 3,366 (3) | 3,179 (3) | 5,796 (4) | `0 / 0 / 0 / 0` |
| **S39** | 7,480 (8) | 3,179 (2) | 4,862 (2) | 3,552 (3) | `0 / 0 / 0 / 0` |
| **Total** | **54,604 (41)** | **16,643 (11)** | **14,025 (11)** | **19,631 (13)** | **`PASS_ZERO_OVERLAP`** |

---

## 5. Architecture Diagram

```
Causal 5-Frame GPS Kinematics (5 × [lat, lon, hdop] + Δt; T+500 ms target)
   │
   ├──► [Stage 1: Causal GPS Shortlist]
   │       64-beam ordered window (`order`) + Top-5 `gps_shift9` (`base`)
   │
   ├──► [Stage 2: 173-Action Cross-Panel & Empirical Anchor Generator]
   │       ├─ 160 single-slot replacements (32 candidate indices × 5 base slots)
   │       └─  13 two-slot cross-panel pair replacements
   │
   ├──► [Stage 3: Factorized Slot-Loss & Rescue Heads (3 seeds × HGB/ET)]
   │       ├─ Binary 3 dB head (F11): slot_loss[5], resc_gain[45], P(excl | x)
   │       └─ Capped 15 dB head (F14): slot_loss_db[5], resc_gain_db[45], gap_k64_db
   │
   └──► [Stage 4: Convex Blend (0.50 bin + 0.50 dB/15) + Exclusion Gate (ex > 0.15)]
           └─► Deployable Unique 5-Beam Shortlist (`74.91%` GPS fallback on test)
```

---

## 6. Experimental Protocol

- **Development vs. Confirmatory Discipline:** Model families and hyperparameters (`joint_w50_ex15`) were selected solely on `train` + `val` (`11` blocks) and SHA-256 frozen in [`paper/LOCKED_EVAL_PROTOCOL_V1.md`](paper/LOCKED_EVAL_PROTOCOL_V1.md) *before* running `calib` (`14,025` windows / `11` blocks) and `test` (`19,631` windows / `13` blocks) in a single one-shot run (`src/locked_eval_v1.py`).
- **Aggregation & Sensitivity:** Headline numbers weight `S36–S39` equally (`scenario_macro`) and average across `3` seeds (`218, 42, 7`). Uncertainty is audited across stratified paired block bootstrap (`B = 4,000`), equal-block Student-$t$ (`df = 12` over `13` blocks), exact $2^{13} = 8{,}192$ paired block sign-flip permutations, and all `13` Leave-One-Block-Out (LOBO) folds ([`results/final_audit/ci_sensitivity_audit.csv`](results/final_audit/ci_sensitivity_audit.csv)).

---

## 7. Main Results

Locked one-shot test set (`19,631` windows / `13` unseen blocks), reproduced verbatim from [`results/locked_eval_v1/combined_val_calib_test.csv`](results/locked_eval_v1/combined_val_calib_test.csv):

| Method | Category | Seeds | Top-1 (%) | Top-5 Exact (%) | Within-1 dB (%) | Within-3 dB (%) | APL (dB) | Sev >10 dB (%) | Omit-39 APL (dB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `geometry_contiguous` | Deployable (LoS) | 1 | **13.15** | **51.37** | **67.22** | 72.94 | 5.1894 | 18.68 | 4.1144 |
| `gps_shift9` | Deployable (Causal GPS) | 1 | 10.13 | 19.31 | 62.75 | 79.64 | 4.4573 | 15.09 | 3.5947 |
| `const_rescue_1` | Deployable (Fixed Anchor) | 1 | 10.13 | 20.16 | 63.63 | 80.35 | 3.8979 | 13.54 | 3.4678 |
| `beyond64_primary` | Deployable (1-Panel Swap) | 1 | 10.15 | 19.41 | 63.18 | 81.36 | 3.0809 | 10.33 | 2.6059 |
| `f12_gpu_neural_setcover` | Deployable (GPU Neural) | 3 | 6.07 | 37.46 | 63.41 | 73.84 | 5.5320 | 19.19 | 4.1598 |
| `f11_synthesis_hgb_panel_slot` | Deployable (Binary 3 dB) | 3 | 10.31 | 19.94 | 65.00 | 83.37 | 3.0489 | 10.39 | 2.3544 |
| `f15_power_anchors_multihorizon` | Pre-Reg. Secondary | 3 | 10.38 | 20.02 | 65.37 | 83.74 | 2.9659 | 10.18 | 2.3295 |
| **`f14_power_aware_f11` (Champion)** | **Deployable (15 dB Regret)** | **3** | **10.32** | **19.94** | **65.73** | **84.11** | **2.8843** | **9.80** | **2.3152** |
| *`oracle_173action_ceiling_diag`* | *Hindsight Ceiling (Non-deployable)* | *1* | *14.73* | *24.37* | *76.74* | *95.00* | *0.9975* | *1.81* | *0.9771* |

---

## 8. Baseline Comparisons

Matched paired contrasts for `f14_power_aware_f11` on locked `test` (`results/final_audit/ci_sensitivity_audit.csv`):

| Contrast | ΔWithin-3 dB (Macro) | ΔAPL (Macro) | Block Bootstrap 95% CI (ΔAPL) | Block Student-$t$ (`df=12`) 95% CI (ΔAPL) | Exact $2^{13}$ Sign-Flip $p$ | 13-Fold LOBO ΔAPL Range |
|---|---:|---:|---|---|---:|---|
| **`f14` vs `gps_shift9`** | **`+4.47 pp`** | **`-1.5730 dB`** | `[-1.8750, -0.7863]` | `[-2.1524, -0.5009]` | `0.00391` | `[-1.7363, -1.0948]` |
| **`f14` vs `const_rescue_1`** | **`+3.76 pp`** | **`-1.0135 dB`** | `[-1.2013, -0.6827]` | `[-1.8652, -0.1829]` | `0.00879` | `[-1.0799, -0.8359]` |
| **`f14` vs `f11` (Ablation)** | `+0.74 pp` | `-0.1646 dB` | `[-0.2242, -0.0223]` | `[-0.2247, +0.0274]` *(crosses 0)* | `0.00586` | `[-0.2006, -0.0404]` |

- **Leave-One-Scenario-Out (LOSO) Minimums on Locked Test:** `f14 − gps` `≥ +3.24 pp` 3 dB and `≤ -1.2228 dB` APL; `f14 − ctrl` `≥ +1.31 pp` 3 dB and `≤ -0.3805 dB` APL across all 4 leave-one-scenario-out folds.
- **Cross-Seed Consistency on Locked Test (`218 / 42 / 7`):** Within-3 dB `84.25% / 84.07% / 84.00%` (`std = 0.11 pp`), APL `2.801 / 2.934 / 2.917 dB` (`std = 0.059 dB`).

---

## 9. Ablation Studies

- **Continuous `15 dB` Regret vs. Binary `3 dB` Loss (`f14` vs `f11`):** Lowers APL by `-0.1646 dB` (`-0.58 pp` severe outages `>10 dB`, `+0.74 pp` Within-1 dB) and lifts `K64`-excluded rescues from `877.0` to `995.3 / 3,193`, winning `13/13` LOBO macro folds (gains largest in `S39 Block 12` at `-0.77 dB`).
- **Exact-Accuracy vs. Power Objective (`f12` vs `f14`):** `f12_gpu_neural_setcover` doubles Top-5 exact accuracy (`37.46%` vs `19.94%`) yet drops Within-3 dB to `73.84%` (`5.5320 dB` APL, `1,521` losses vs `347.3` rescues).
- **RGB Multimodal Ablation (`F05` / `rgb_eval`):** Adding synchronized RGB to full-codebook LOSO transfer degraded alternative-beam success (`-25.28 pp`) and failed to beat matched GPS controls reliably (`AUDIT/RGB_CONTRIBUTION_ANALYSIS.md`).
- **Measured Inference Latency & Analytical MAC Spectral Efficiency:**
  - `f14` CPU `B=1`: **`147.39 ms`** (`IQR 16.80 ms`); `f14` CPU `B=512`: **`0.372 ms/window`** (`24.48 MB` per seed, `164,511` nodes).
  - Analytical SE proxy (`T_p = 100 us` assumed, `T_f = 20 ms`, `SNR = 10 dB`): `f14 = 2.831 bps/Hz` vs `gps_shift9 = 2.677` vs `serial_k64_oracle = 2.041` (`0.32` overhead) vs `exhaustive_k256 = 0.000` (`AUDIT/PHYSICAL_LAYER_DEPLOYMENT_AUDIT.md`).

---

## 10. Limitations

1. **Moderate Block Count & Single-Dataset Scope:** All `13` test blocks (`3, 3, 4, 3`) come from DeepSense 6G Scenarios 36–39; `4,000` bootstrap draws do not create `4,000` independent drives. External replication on a new city/fleet dataset remains open.
2. **Offline Power Replay vs. Closed-Loop RF:** Power savings are measured offline from logged 256-beam RSS vectors; analytical probing (`100 us`) and SE calculations have not been verified over live 60 GHz phased-array links.
3. **Unbatched `B=1` Python Dispatch (`147.39 ms`):** Real-time `< 20 ms` single-frame edge execution of `f14` requires C++/ONNX compilation or tree distillation.
4. **Hard Scenario 38 Block 22 (`n=2,804`):** `f14` reaches `45.30%` Within-3 dB (`7.98 dB` APL) vs `gps` `40.09%` (`10.44 dB`), leaving extreme non-line-of-sight exclusions beyond static anchor priors unresolved.
5. **Manuscript Status:** [`paper/TVT/author_template.tex`](paper/TVT/author_template.tex) intentionally keeps scholarly prose blank for independent human authorship under IEEE TVT ethics.

---

## 11. Installation

```bash
python -m venv .venv
# Activate virtual environment, then install CI / CPU dependencies:
python -m pip install --upgrade pip
python -m pip install -r requirements-ci.txt
```

---

## 12. Reproduction Commands

### Public Clean-Checkout Suite (Zero Private Data Required)
```bash
# 1. Run all unit, synthetic, and public-evidence tests (matches GitHub Actions CI)
python -m pytest -q -m "not local_data and not cuda" tests
# 2. Rebuild tracked Stage 299 + paired-geometry summary evidence into a temp directory
python paper/rebuild_evidence.py /tmp/rebuild_out
```

### Local Full Integration & Audit Suite (Requires Local DeepSense Shards & Checkpoints)
```bash
# 1. Run full CPU suite including split-identity and frozen checkpoint/locked-eval replay checks
python -m pytest -q -m "not cuda" tests
# 2. Re-run read-only per-block, 13-fold LOBO, and CI sensitivity audit
python -m src.final_statistical_audit
# 3. Verify frozen locked evaluation artifacts without altering test outputs
python -m src.locked_eval_v1 --verify-only
```

---

## 13. Repository Structure

| Tier | Path | Role |
|---|---|---|
| **Tier 1 (Authoritative)** | [`results/locked_eval_v1/combined_val_calib_test.csv`](results/locked_eval_v1/combined_val_calib_test.csv) | Locked one-shot confirmatory results (`Val`, `Calib`, `Test`). |
| **Tier 1 (Authoritative)** | [`results/final_audit/STATISTICAL_AUDIT_REPORT.md`](results/final_audit/STATISTICAL_AUDIT_REPORT.md) | 13-block 3-seed breakdown, 13 LOBO folds, CI sensitivity & split zero-overlap proof. |
| **Tier 1 (Authoritative)** | [`AUDIT/FINAL_REPOSITORY_AUDIT.md`](AUDIT/FINAL_REPOSITORY_AUDIT.md) | Forensic repository audit reconciling all historical files. |
| **Tier 1 (Authoritative)** | [`AUDIT/PRIOR_ART_AND_NOVELTY_MATRIX.md`](AUDIT/PRIOR_ART_AND_NOVELTY_MATRIX.md), [`AUDIT/F14_POWER_AWARE_VALIDATION.md`](AUDIT/F14_POWER_AWARE_VALIDATION.md), [`AUDIT/PHYSICAL_LAYER_DEPLOYMENT_AUDIT.md`](AUDIT/PHYSICAL_LAYER_DEPLOYMENT_AUDIT.md) | Phases 4–6 novelty, F14 ablation, and PHY/deployment audits. |
| **Tier 1 (TVT Kit)** | [`paper/TVT/TVT_SUBMISSION_CHECKLIST.md`](paper/TVT/TVT_SUBMISSION_CHECKLIST.md), [`paper/TVT/author_template.tex`](paper/TVT/author_template.tex), [`paper/TVT/references.bib`](paper/TVT/references.bib) | IEEE TVT human-author template, `tab1`–`tab6`, `fig1`–`fig6`, `38` verified references. |
| **Tier 1 (Audit Signoff)** | [`FINAL_ANTIGRAVITY_AUDIT.md`](FINAL_ANTIGRAVITY_AUDIT.md) | Final CI, test-suite, SHA-256 integrity, and publication-readiness assessment. |
| **Historical / Superseded** | `paper/EXPERIMENT_TRACKER.md`, `paper/AUTONOMOUS_5H_TRACKER.md`, `paper/TVT/manuscript.tex`, root `STAGE*_AUDIT.md` | Preserved for provenance only; **not** authoritative headline metrics. |

---

## 14. Citation Information

When using DeepSense 6G V2V Scenarios 36–39, please cite the primary dataset authors ([`paper/TVT/references.bib`](paper/TVT/references.bib)):
- A. Alkhateeb *et al.*, "DeepSense 6G: A Large-Scale Real-World Multi-Modal Sensing and Communication Dataset," *IEEE Communications Magazine*, 2023, DOI: `10.1109/MCOM.006.2200730`.
- J. Morais *et al.*, "Position-Aided Beam Prediction in the Real World: How Useful GPS Locations Actually Are?" (*ICC 2023*) and "DeepSense-V2V: A Large-Scale Multi-Modal Sensing and Communication Dataset for V2V Communications," *IEEE Transactions on Vehicular Technology*, 2025, DOI: `10.1109/TVT.2025.3578349`.
