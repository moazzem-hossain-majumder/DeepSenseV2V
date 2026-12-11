# DeepSenseV2V — Power-Aware 5-Beam V2V Forecasting & Submodular Shortlist Rescue (Scenarios 36–39)

> **Canonical Narrative Registry ([`FINAL_SOURCE_OF_TRUTH.md`](FINAL_SOURCE_OF_TRUTH.md)):** This repository's primary intended *IEEE Transactions on Vehicular Technology (TVT)* submission is **Story A (`f14_power_aware_f11` Power-Aware 5-Beam Shortlist Selection & Cross-Panel Candidate-Exclusion Rescue)**. Earlier `Stage 299` development-only (`val`) RGB-vs-GPS Swin working drafts (**Story B**: `paper/V2V_BEAM_FORECASTING_MANUSCRIPT.md`, `paper/TVT/manuscript.{tex,pdf}`) are preserved read-only with explicit historical banners for provenance and are **not** the active submission manuscript ([`paper/TVT/README.md`](paper/TVT/README.md)).  
> **Suggested GitHub Description:** *Power-aware 5-beam V2V mmWave forecasting and submodular cross-panel candidate-rescue research on DeepSense 6G Scenarios 36–39 (256-beam codebook, trajectory-block isolation, one-shot locked test, and reproducible CI).*  
> **Suggested GitHub Topics:** `mmwave`, `v2v`, `beam-prediction`, `deepsense-6g`, `vehicular-communications`, `ieee-tvt`, `submodular-optimization`, `reproducible-research`

---

## 1. Research Problem

Exhaustive 60 GHz beamforming over a 256-beam (`4 × 64`-panel) vehicle-to-vehicle (V2V) codebook (`25.6 ms` at an analytical `100 us/probe`) violates a `20 ms` MAC frame budget and approaches worst-case directional beam-alignment dwell (`29.1–174.5 ms`). Predicting a **5-beam probe shortlist** (`0.5 ms` analytical sweep, `2.5%` frame overhead) `+500 ms` ahead mitigates this probing bottleneck—**but only if the shortlist maximizes received signal power rather than exact beam-index classification probability**.

Across **DeepSense 6G Scenarios 36–39** (`104,903` aligned windows across `76` contiguous recording blocks), exact-beam geometry and neural classifiers suffer a striking **exact-accuracy vs. received-power paradox** (`tab1`, `fig2`): analytic LoS geometry achieves **`51.37%` Top-5 exact accuracy** on the locked test set yet yields only **`72.94%` Within-3 dB survival** and **`5.1894 dB` Average Power Loss (APL)**, because **`3,193 / 19,631` test windows** have every beam in the contiguous 64-beam GPS window miss the global 256-beam peak by `> 3 dB` (**cross-panel candidate exclusion**).

---

## 2. Research Contributions (Four-Axis Scientific Framing)

Grounded in frozen confirmatory evidence ([`results/locked_eval_v1/combined_val_calib_test.csv`](results/locked_eval_v1/combined_val_calib_test.csv)), mathematical proofs ([`AUDIT/F14_POWER_AWARE_VALIDATION.md`](AUDIT/F14_POWER_AWARE_VALIDATION.md)), and a **48-paper Crossref-verified prior-art audit** ([`AUDIT/PRIOR_ART_AND_NOVELTY_MATRIX.md`](AUDIT/PRIOR_ART_AND_NOVELTY_MATRIX.md)):

1. **Submodular Facility-Location Theory & Exact 1-Exchange Lower Bound (Algorithmic Formulation):**
   - *Proposition 1:* Formalizes capped best-of-$K$ power utility $U_C(S; P) = \max_{b \in S}[C - (P^\star - P(b))]_+$ ($C = 15\text{ dB}$) as a **1-rank Facility-Location monotone submodular function**.
   - *Proposition 2:* Proves mathematically that Bayes-optimal exact-beam posterior Top-$K$ ($\sum_{b \in S}\mathbb{P}(b=b^\star\mid x)$) is **Bayes-inconsistent** for multi-panel channels with cross-panel multipath probability $\epsilon$, incurring $\epsilon C$ excess power regret despite achieving higher exact Top-$K$ accuracy.
   - *Proposition 3:* Proves that `f14`'s backward slot-removal loss $L_k(P)$ and forward rescue gain $G_c(P)$ satisfy the **exact pointwise 1-exchange sandwich** $G_c(P) - L_k(P) \le U_C((S_0\setminus\{b_k\})\cup\{c\}; P) - U_C(S_0; P) \le G_c(P)$, factorizing `160` single swaps into `5 + 32` marginal derivatives while 2-slot removal superadditivity justifies tail-slot eviction (`far`), $\lambda = 1.5 > 1$, and exclusion gating $\hat{p}_{\mathrm{excl}} > 0.15$ (machine-verified in [`tests/test_f14_synthetic.py`](tests/test_f14_synthetic.py)).
2. **Empirical Resolution of the Accuracy-vs-Power Paradox & Null Camera Rescue (Experimental Finding):** On locked `test`, `geometry_contiguous` (`51.37%` exact) and GPU `PanelMixNet` `f12` (`37.46%` exact) lose by `> 2.3 dB` APL (`5.189` and `5.532 dB`) to `f14` (`19.94%` exact, **`84.11%` Within-3 dB**, **`2.8843 dB` APL**), which rescues `995.3 / 3,193` $K_{64}$-excluded misses (`8.5 : 1` gain/loss ratio), whereas synchronized 9-frame RGB (`f05_rgb_beyond64`) yields no causal beyond-$K_{64}$ gain over permuted images (`87.00%` vs `86.97%` on `val`).
3. **Zero-Overlap 4-Split Block Isolation, S39 Trap Control & 13-Fold LOBO (Evaluation Protocol):** Enforces zero block/sequence/raw-row overlap (`train 41` / `val 11` / `calib 11` / `locked test 13` blocks), pre-registered SHA-256 checkpoint freezing, a zero-ML Scenario 39 beam-concentration trap control (`const_rescue_1`), and 5-way statistical sensitivity (`B=4000` block bootstrap, `df=12` Student-$t$, exact $2^{13}$ sign-flip, micro average, 13-fold LOBO).
4. **Transparent Reproducibility & PHY Boundaries (Engineering Implementation):** Separates Tier A clean-checkout CI checks from Tier B frozen replay and Tier C raw-data training ([`FINAL_REPRODUCIBILITY_SCOPE.md`](FINAL_REPRODUCIBILITY_SCOPE.md)), and separates offline logged-power utility, analytical `100 us/probe` SE proxies, and measured `B=1` (`147.39 ms`) vs `B=512` (`0.372 ms/win`) CPU latency.

---

## 3. Methodology (`f14_power_aware_f11`)

- **Base Shortlist (`gps_shift9`):** Causal 5-frame GPS trajectory ranking with training-calibrated panel-index `shift_9` forms $S_0 \subset K_{64}$ ($|S_0| = 5$).
- **173-Action Cross-Panel & Anchor Exchange Space (`f11_build_action_sets`):** Evaluates `160` single-slot swaps (`5` base slots $\times$ [`15` cross-panel relative offsets + `8` training-only scenario-balanced anchors + `9` symmetric across-panel mirrors]) + `13` two-slot symmetric cross-panel pair swaps replacing the two lowest-ranked GPS slots (`far`). Inner hyperparameters (`joint_w50_ex15`) were selected via 2-scenario inner cross-fitting (`src/study_v3_f11.py:200-205`).
- **Blended Marginal Utility & Safe Fallback Gate:** Combines `HistGradientBoostingRegressor` + `ExtraTreesRegressor` estimates of binary `3 dB` survival (`0.50`) and normalized capped `15 dB` facility-location derivatives (`0.50`, $\lambda = 1.5$), falling back to `gps_shift9` whenever $\hat{p}_{\mathrm{excl}}(x) \le 0.15$, margin $\le 0.005$, or `pos_in_seq < 8` (`74.91%` fallback on locked test).

---

## 4. Dataset Description & Attribution

- **Source Platform:** **DeepSense 6G V2V Testbed** (real-world US vehicular 60 GHz measurements, Alkhateeb *et al.*, *IEEE ComMag* 2023; Morais *et al.*, *IEEE TVT* 2025, `Scenarios 36, 37, 38, 39` — `4 × 64 = 256` beams). **Not** collected in Bangladesh.
- **Zero-Overlap 4-Split Block Isolation** ([`results/final_audit/split_identity_verification.csv`](results/final_audit/split_identity_verification.csv)):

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
Causal 5-Frame GPS Kinematics (offsets {-8,-6,-4,-2,0}; target t+5 / +500 ms)
   │
   ├──► [Stage 1: Causal GPS Shortlist] ──► K64 window (`order`) + Top-5 `gps_shift9` (S_0)
   ├──► [Stage 2: 173-Action Cross-Panel Exchange Space]
   │       ├─ 160 single swaps: S_0 \ {b_k} U {c}  (exact sandwich: G_c - L_k <= dU_C <= G_c)
   │       └─  13 pair swaps:   evict 2 weakest slots (`far`) for symmetric cross-panel pairs
   ├──► [Stage 3: Factorized Marginal Derivative Heads (3 seeds {218,42,7} × HGB + ET)]
   │       ├─ Binary 3 dB derivatives (F11): L_k^{(3dB)}[5], G_c^{(3dB)}[45], P(excl_64 | x)
   │       └─ Capped 15 dB derivatives (F14): L_k^{(15dB)}[5], G_c^{(15dB)}[45], gap_64_db
   └──► [Stage 4: 50/50 Convex Blend (lam=1.5) + Gate (P_excl > 0.15, tau=0.005)]
           └─► Guaranteed 5 Unique Beams (`74.91%` safe GPS fallback on locked test)
```

---

## 6. Experimental Protocol

- **One-Shot Confirmatory Discipline:** Model selection (`joint_w50_ex15`) and Study V4's 2-miss stopping rule (`f15`, `f16` -> stop before `f17`) occurred exclusively on `train` + `val` (`11` blocks). Checkpoints were SHA-256 frozen in [`paper/LOCKED_EVAL_PROTOCOL_V1.md`](paper/LOCKED_EVAL_PROTOCOL_V1.md) before evaluating `calib` (`14,025` windows) and `test` (`19,631` windows) once (`src/locked_eval_v1.py`).
- **Multi-Estimator Statistical Audit:** Headline metrics weight `S36–S39` equally (`scenario_macro`) across `3` seeds (`218, 42, 7`), audited across `B = 4,000` paired block bootstrap, equal-block Student-$t$ (`df = 12`), exact $2^{13} = 8{,}192$ block sign-flip permutations, and all `13` LOBO folds ([`results/final_audit/STATISTICAL_AUDIT_REPORT.md`](results/final_audit/STATISTICAL_AUDIT_REPORT.md)).

---

## 7. Main Results (Locked One-Shot Test: `19,631` Windows / `13` Blocks)

Verbatim from [`results/locked_eval_v1/combined_val_calib_test.csv`](results/locked_eval_v1/combined_val_calib_test.csv):

| Method | Category | Seeds | Top-1 (%) | Top-5 Exact (%) | Within-1 dB (%) | Within-3 dB (%) | APL (dB) | Sev >10 dB (%) | Omit-39 APL (dB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `geometry_contiguous` | Deployable (LoS) | 1 | **13.15** | **51.37** | **67.22** | 72.94 | 5.1894 | 18.68 | 4.1144 |
| `gps_shift9` | Deployable (Causal GPS) | 1 | 10.13 | 19.31 | 62.75 | 79.64 | 4.4573 | 15.09 | 3.5947 |
| `const_rescue_1` | Deployable (S39 Control) | 1 | 10.13 | 20.16 | 63.63 | 80.35 | 3.8979 | 13.54 | 3.4678 |
| `beyond64_primary` | Deployable (1-Panel Swap) | 1 | 10.15 | 19.41 | 63.18 | 81.36 | 3.0809 | 10.33 | 2.6059 |
| `f12_gpu_neural_setcover` | Deployable (GPU Neural) | 3 | 6.07 | 37.46 | 63.41 | 73.84 | 5.5320 | 19.19 | 4.1598 |
| `f11_synthesis_hgb_panel_slot` | Deployable (Binary 3 dB) | 3 | 10.31 | 19.94 | 65.00 | 83.37 | 3.0489 | 10.39 | 2.3544 |
| `f15_power_anchors_multihorizon` | Pre-Reg. Secondary | 3 | 10.38 | 20.02 | 65.37 | 83.74 | 2.9659 | 10.18 | 2.3295 |
| **`f14_power_aware_f11` (Champion)** | **Deployable (15 dB Regret)** | **3** | **10.32** | **19.94** | **65.73** | **84.11** | **2.8843** | **9.80** | **2.3152** |
| *`oracle_173action_ceiling_diag`* | *Hindsight Ceiling (Non-deployable)* | *1* | *14.73* | *24.37* | *76.74* | *95.00* | *0.9975* | *1.81* | *0.9771* |

---

## 8. Baseline & Statistical Sensitivity Comparisons (`f14` on Locked Test)

| Contrast | ΔWithin-3 dB (Macro) | ΔAPL (Macro) | Block Bootstrap 95% CI (ΔAPL) | Equal-Block Student-$t$ (`df=12`) 95% CI (ΔAPL) | Exact $2^{13}$ Sign-Flip $p$ | 13-Fold LOBO ΔAPL Range |
|---|---:|---:|---|---|---:|---|
| **`f14` vs `gps_shift9`** | **`+4.47 pp`** | **`-1.5730 dB`** | `[-1.8750, -0.7863]` | `[-2.1524, -0.5009]` | `0.00391` | `[-1.7363, -1.0948]` |
| **`f14` vs `const_rescue_1`** | **`+3.76 pp`** | **`-1.0135 dB`** | `[-1.2013, -0.6827]` | `[-1.8652, -0.1829]` | `0.00879` | `[-1.0799, -0.8359]` |
| **`f14` vs `f11` (Ablation)** | `+0.74 pp` | `-0.1646 dB` | `[-0.2242, -0.0223]` | `[-0.2247, +0.0274]` *(crosses 0; heteroscedastic block skew)* | `0.00586` | `[-0.2006, -0.0404]` |

- **4-Fold LOSO Minimums on Test:** `f14 − gps` `≥ +3.24 pp` 3 dB (`≤ -1.2228 dB` APL); `f14 − ctrl` `≥ +1.31 pp` 3 dB (`≤ -0.3805 dB` APL).
- **3-Seed Stability (`218 / 42 / 7`):** `84.25% / 84.07% / 84.00%` Within-3 dB (`SD = 0.11 pp`); `2.801 / 2.934 / 2.917 dB` APL (`SD = 0.059 dB`).

---

## 9. Ablation Studies & Physical-Layer / Compute Benchmarks

- **Continuous `15 dB` vs. Binary `3 dB` (`f14` vs `f11`):** Lowers APL by `-0.1646 dB`, raises Within-1 dB by `+0.74 pp`, increases $K_{64}$-excluded rescues from `877.0` to `995.3 / 3,193`, and wins `13/13` LOBO macro folds (concentrated in multi-dB rescue block `S39 B12` `-0.770 dB`, explaining why equal-block `df=12` Student-$t$ spans `[-0.225, +0.027] dB`).
- **Synchronized RGB Null Control (`f05_rgb_beyond64`):** 9-frame EfficientNet-B3 front/rear RGB + GPS (`87.00%` `val` Within-3 dB) matched train-permuted (`86.97%`) and eval-shuffled (`86.91%`) controls.
- **Measured Compute Latency ([`inference_latency.csv`](results/locked_eval_v1/inference_latency.csv)):** `f14` CPU `B=1` takes **`147.39 ms`** (`IQR 16.80 ms`, sequential Python dispatch across `164,511` nodes, `24.48 MB`/seed) vs **`0.372 ms/window`** batched (`B=512`); GPU `f12` takes `17.98 ms` (CPU) / `24.63 ms` (RTX 4060 CUDA) at `B=1`.
- **Analytical Spectral Efficiency ([`spectral_efficiency.csv`](results/locked_eval_v1/spectral_efficiency.csv), `t_p = 100 us` assumed, `T_f = 20 ms` — analytical model, NOT measured RF):**
  - At $\gamma_0 = 10\text{ dB}$: `f14 = 2.831 bps/Hz`, `gps_shift9 = 2.677`, `f12 = 2.568`, `serial_k64_oracle = 2.041`, `exhaustive_k256 = 0.000`.
  - At $\gamma_0 = 15\text{ dB}$: `f14 = 4.218 bps/Hz`, `gps_shift9 = 3.985`, `f12 = 3.822`, `serial_k64_oracle = 2.998`, `exhaustive_k256 = 0.000`.

---

## 10. Limitations

1. **Single-Dataset / 13-Block Scope:** All `13` test blocks come from DeepSense 6G Scenarios 36–39 (`4,000` bootstrap draws do not create `4,000` independent drives). Generalization to new cities, routes, or antenna hardware requires external replication.
2. **Offline Logged-Power Replay vs. Live RF:** Probing duration (`100 us`), Doppler $T_c = 83.3~\mu\text{s}$ vs spatial dwell (`29.1–174.5 ms`), and $\eta_{\text{eff}}$ are analytical/offline; no closed-loop over-the-air 60 GHz RF testbed experiment has been run.
3. **Uncompiled `B=1` CPU Latency (`147.39 ms` > `20 ms` Frame Budget):** Single-frame real-time execution requires C++/ONNX/`treelite` export or single-model distillation.
4. **Hard Urban Blockage (`S38 Block 22`, $n=2{,}804$):** `f14` reaches `45.30%` Within-3 dB (`7.98 dB` APL) vs `gps` `40.09%` (`10.44 dB`); causal $\hat{p}_{\mathrm{excl}}$ stratifies S38 severe risk (`0.72%` Q1 to `38.23%` Q4), motivating adaptive $K > 5$ probing.
5. **Unfinished Human Manuscript Prose:** [`paper/TVT/author_template.tex`](paper/TVT/author_template.tex) intentionally keeps scholarly prose blank for human authoring under IEEE TVT Rule 9.

---

## 11. Installation

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -r requirements-ci.txt
```

---

## 12. Reproduction Commands & Three-Tier Scope ([`FINAL_REPRODUCIBILITY_SCOPE.md`](FINAL_REPRODUCIBILITY_SCOPE.md))

```bash
# Tier A — Public Clean-Checkout CI (synthetic unit/theory tests, CSV-to-table parity, SHA-256 tamper checks;
# does NOT re-run raw-data training or frozen .joblib inference on private .npz shards):
python -m pytest -q -m "not local_data and not cuda" tests
python paper/rebuild_evidence.py /tmp/rebuild_out

# Tier B — Local Frozen-Artifact Replay & Zero-Overlap Split Audit (requires local data/processed & checkpoints):
python -m pytest -q -m "not cuda" tests
python -m src.final_statistical_audit
```

---

## 13. Repository Structure & Canonical Source-of-Truth Hierarchy

| Role | Path | Description |
|---|---|---|
| **Root Source of Truth** | [`FINAL_SOURCE_OF_TRUTH.md`](FINAL_SOURCE_OF_TRUTH.md) | Resolves Story A (primary TVT paper) vs Story B (retired dev study). |
| **Claim & Readiness Audits** | [`FINAL_CLAIM_CONSISTENCY_REPORT.md`](FINAL_CLAIM_CONSISTENCY_REPORT.md), [`FINAL_MANUSCRIPT_READINESS_REPORT.md`](FINAL_MANUSCRIPT_READINESS_REPORT.md), [`FINAL_REPRODUCIBILITY_SCOPE.md`](FINAL_REPRODUCIBILITY_SCOPE.md), [`UPDATED_IEEE_TVT_ACTION_CHECKLIST.md`](UPDATED_IEEE_TVT_ACTION_CHECKLIST.md) | Complete claim reconciliation, Section I–VIII blueprint, mandatory equations, Tier A/B/C scope, and author checklist. |
| **Confirmatory Results** | [`results/locked_eval_v1/combined_val_calib_test.csv`](results/locked_eval_v1/combined_val_calib_test.csv), [`results/final_audit/STATISTICAL_AUDIT_REPORT.md`](results/final_audit/STATISTICAL_AUDIT_REPORT.md) | Frozen one-shot `Val`/`Calib`/`Test` outputs, 13-block 3-seed table, 13-fold LOBO, 5-way CI sensitivity. |
| **Technical Audits** | [`AUDIT/PRIOR_ART_AND_NOVELTY_MATRIX.md`](AUDIT/PRIOR_ART_AND_NOVELTY_MATRIX.md), [`AUDIT/F14_POWER_AWARE_VALIDATION.md`](AUDIT/F14_POWER_AWARE_VALIDATION.md), [`AUDIT/PHYSICAL_LAYER_DEPLOYMENT_AUDIT.md`](AUDIT/PHYSICAL_LAYER_DEPLOYMENT_AUDIT.md), [`AUDIT/FINAL_REPOSITORY_AUDIT.md`](AUDIT/FINAL_REPOSITORY_AUDIT.md) | 48-paper comparison matrix, Propositions 1–3 proofs, PHY/latency audit, forensic repo audit. |
| **IEEE TVT Package** | [`paper/TVT/README.md`](paper/TVT/README.md), [`paper/TVT/author_template.tex`](paper/TVT/author_template.tex), [`paper/TVT/AUTHOR_EVIDENCE_BRIEF.md`](paper/TVT/AUTHOR_EVIDENCE_BRIEF.md), [`paper/TVT/references.bib`](paper/TVT/references.bib) | Sole active TVT LaTeX template, `tab1..6`, `fig1..6`, and **48 Crossref-verified references**. |
| **Historical / Superseded** | `paper/V2V_BEAM_FORECASTING_MANUSCRIPT.md`, `paper/TVT/manuscript.{tex,pdf}`, `IEEE_TVT_FINAL_READINESS.md`, `PUBLICATION_CLAIM_MATRIX.md` | Banner-labeled historical Story B (`Stage 299` `val`-only) records; **do not submit**. |

---

## 14. Citation Information

Please cite the primary DeepSense 6G V2V dataset publications ([`paper/TVT/references.bib`](paper/TVT/references.bib)):
- A. Alkhateeb *et al.*, "DeepSense 6G: A Large-Scale Real-World Multi-Modal Sensing and Communication Dataset," *IEEE Communications Magazine*, 2023, DOI: `10.1109/MCOM.006.2200730`.
- J. Morais *et al.*, "Position-Aided Beam Prediction in the Real World: How Useful GPS Locations Actually Are?" (*ICC 2023*) and "DeepSense-V2V: A Vehicle-to-Vehicle Multi-Modal Sensing, Localization, and Communications Dataset," *IEEE Transactions on Vehicular Technology*, 2025, DOI: `10.1109/TVT.2025.3578349`.
