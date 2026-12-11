# Prior-Art Comparison Matrix & Novelty Positioning (IEEE TVT Audit)

**Status:** Authoritative Phase 4 Audit  
**Verified Bibliography Source:** [`paper/TVT/REFERENCES_VERIFIED.md`](../paper/TVT/REFERENCES_VERIFIED.md) (`38` total verified entries: `36` Crossref-verified publisher DOI records + `2` primary benchmark/preprint URLs)  

---

## 1. Purpose and Fair-Comparison Discipline

A senior IEEE TVT reviewer will reject unsupported claims that an engineered ensemble combining GPS, 256-beam codebooks, and ML reranking is fundamentally new when multimodal V2V beam prediction already exists in the literature. Furthermore, published accuracy numbers across papers cannot be compared numerically as if obtained under identical experimental conditions whenever they differ in:
1. **Beam Codebook Size (`M = 64` single-panel vs. `M = 256` 4-panel omni-directional)**;
2. **Split Protocol (random window-level splits vs. trajectory-block isolation vs. unseen scenarios)**;
3. **Evaluation Objective (exact Top-K beam-index accuracy vs. received-power utility such as Within-3 dB success and Average Power Loss)**; and
4. **Forecast Horizon (`k = 0` current-step estimation vs. `500 ms` future forecasting)**.

Accordingly, this document:
- Builds an explicit comparison matrix anchored solely to verified primary records;
- Separates faithful matched comparators evaluated on our exact 256-beam/4-split partitions from non-comparable literature numbers; and
- Defines the **narrowest, scientifically defensible novelty claim** for `f14_power_aware_f11`.

---

## 2. Structured Prior-Art Comparison Matrix

| Study & Venue | Dataset | Codebook | Modalities | Horizon | Candidate Gen. | Training Objective | Primary Metric | Split Protocol | Power Utility Evaluated? | Relationship / Limitation Relative to Present Work |
|---|---|---|---|---|---|---|---|---|---|---|
| **Fabiani et al.** (Asilomar 2024, `doi:10.1109/ieeeconf60004.2024.10942842`) | DeepSense V2V (Scenarios 36–39) | 256-beam (4×64) | Dual cameras (RGB) + GPS | Multi-step V2V forecast | Direct full-codebook network | Cross-entropy over beam classes | Top-K exact beam accuracy | Scenario / sequence splits | Limited / not factorized rescue | Closest multimodal V2V architecture comparator; relies on standard classification rather than factorized 5-beam power-deficit reranking. Direct numerical scores not re-used where splits differ. |
| **Mollah, Wang & Fang** (GLOBECOM 2025, `doi:10.1109/globecom59602.2025.11432270`) | DeepSense V2V (Scenarios 36–39) | **64-beam** | Multimodal sensors | Short-horizon / current | Full 64-beam softmax | Cross-entropy classification | Top-K exact accuracy | **Random 60/20/20** sample split | Primary focus on exact beam ID | Different codebook (`64` vs `256`), random sample-level splitting (high temporal autocorrelation leakage risk), and no 5-beam constrained power-rescue formulation. Non-comparable headline percentages. |
| **Morais et al.** (IEEE TVT 2025, `doi:10.1109/tvt.2025.3578349`; ICC 2023, `doi:10.1109/icc45041.2023.10278998`) | DeepSense 6G V2V (Scen. 36–39) | 64 / 256 | GPS / multi-modal | Position-to-beam | Direct beam lookup / ML | Classification / empirical study | Top-K exact & APL | Scenario-level | Yes (identifies position noise & multi-panel challenges) | Establishes the benchmark dataset and demonstrates that GPS predicts geometric AoA well up to panel ambiguity/orientation offsets. |
| **Arnold et al. (BeamBench)** (2022, author-hosted PDF) | DeepSense 6G cross-environment | 64-beam | Vision + position | Cross-scenario | Full softmax | Cross-entropy | Top-K accuracy & distribution shift | Cross-scenario generalization | Emphasizes shift fragility | Motivates testing out-of-distribution generalization rather than random splits, though on 64-beam setups rather than 256-beam V2V rescue. |
| **Gao et al. (CLBP)** (IEEE TMC 2026, `doi:10.1109/tmc.2026.3674213`) | V2V multimodal | Directional codebook | RGB + LiDAR (loss-tolerant) | Dynamic V2V | Cross-modal distillation / missing-modality handling | Cross-modal feature recovery | Exact Top-K & miss robustness | V2V trajectory splits | Secondary to beam classification | Addresses missing-modality sensor tolerance using LiDAR+RGB; requires LiDAR not uniformly present/reliable across Scenarios 36–39 GPS-only fallback regimes. |
| **Wang et al.** (IEEE PIMRC 2026, `doi:10.1109/pimrc69400.2026.11711825`) | DeepSense / vehicular | Directional codebook | Multimodal | Cross-environment | Pairwise ranking head | Power-informed pairwise ranking | Cross-env beam utility | Cross-environment | **Yes** (power-informed ranking) | Closest conceptual work in using power-aware ranking signals; differs in full-codebook neural ranking vs. our constrained `K=5` slot-loss + candidate-rescue decomposition. |
| **Huo et al.** (IEEE PIMRC 2026, `doi:10.1109/pimrc69400.2026.11711703`) | DeepSense V2V | 256-beam | Multimodal / LLM scaling | V2V forecasting | Foundation / multimodal encoder | Next-beam / sequence modeling | Accuracy across scenarios | V2V scenario evaluation | Highlights S38/S39 shift | Independently notes scenario-dependent robustness limits on DeepSense V2V. |
| **Heng et al.** (IEEE TWC 2022/2024; IEEE ComMag 2024) | Site-specific mmWave | Codebook-free / wide probing beams | Environment / probing beams | Two-stage probing | Learned site-specific probing shortlist | Expected received SNR / power maximization | **SNR / Power gap vs exhaustive** | Fixed-site & mobile simulation | **Yes (core metric)** | Pioneers end-to-end power-gap probing optimization via neural probing beams; operates over RF probing waveforms in a site-specific BS setting rather than non-RF GPS-anchored V2V candidate-rescue decomposition. |
| **Matched Neural Set-Cover Baseline (`f12_gpu_neural_setcover`, Ours)** | DeepSense V2V Scen. 36–39 | **256-beam** | GPS (+S38 RGB) | `+500 ms` future (`5-step`) | Direct 173-action / 4-panel neural scorer | Neural set-cover / exact beam weighting | Exact Top-5, Within-3 dB, APL | **Exact matched 4-split block isolation** | **Yes** | Achieves high exact Top-5 (`37.46%` test vs F14 `19.94%`) yet poor power utility (`73.84%` 3 dB, `5.5320 dB` APL), exposing the classification-vs-power paradox. |
| **Champion `f14_power_aware_f11` (Ours)** | DeepSense V2V Scen. 36–39 | **256-beam** (`5`-beam probe budget) | **GPS kinematics (deployable baseline)** | **`+500 ms` future** | **64-beam GPS window + structured 4-panel / anchor 173-action space** | **Factorized slot-loss + candidate-rescue with capped `15 dB` regret blended with `3 dB` indicator** | **Within-3 dB, Within-1 dB, APL (dB), Sev >10 dB** | **Strict 4-split block isolation (`train/val/calib/test`) + 13 LOBO folds** | **Yes (primary optimization target)** | Replaces exact-beam classification with marginal shortlist rescue utility under exact `K=5` probe budget. Confirmed on locked test (`84.11%` 3 dB, `2.8843 dB` APL). |

---

## 3. Matched Published-Baseline Feasibility Audit

During Phase 4 we asked: *Which published multimodal baseline can be reproduced strictly fairly on identical 256-beam, 5-beam-budget, block-isolated partitions across Scenarios 36–39?*

1. **Direct Cross-Paper Reproduction Blockers:**
   - **Mollah et al. (GLOBECOM 2025):** Uses a **64-beam** target and **random 60/20/20 splits** across mixed blocks, preventing an apples-to-apples comparison on our `256`-beam omni-directional block-isolated testbed without altering both the label space and temporal leakage guard.
   - **Gao et al. (CLBP, TMC 2026):** Requires LiDAR inputs that are outside the GPS/RGB experimental pipeline verified in `data/processed/locked_eval_v1/`.
   - **Heng et al. (TWC 2022/2024):** Optimizes learned analog probing beams / channel matrices directly from RF steering models rather than predicting discrete off-the-shelf 256-beam indices from tabular GPS trajectories and scenario-invariant heuristics.
2. **Matched Protocol Benchmarks Actually Implemented & Verified:**
   To keep baseline comparisons rigorous rather than rhetorical, we implemented and evaluated **eight matched comparators on identical frozen windows, identical `256`-beam power tensors, and an identical `K=5` beam shortlist budget** (`results/locked_eval_v1/combined_val_calib_test.csv`):
   - **Analytic LoS geometry (`geometry_contiguous`)** — achieves the highest Top-5 exact accuracy (`51.37%` test) among non-oracle baselines, yet worst power reliability (`72.94%` Within-3 dB, `5.1894 dB` APL).
   - **Learned causal GPS baseline (`gps_shift9`)** — (`79.64%` Within-3 dB, `4.4573 dB` APL).
   - **Deterministic constant-anchor rescue (`const_rescue_1`)** — non-trivial zero-ML anchor test (`80.35%` Within-3 dB, `3.8979 dB` APL).
   - **Single-panel structured shortlist (`beyond64_primary`)** — (`81.36%` Within-3 dB, `3.0809 dB` APL).
   - **Neural Set-Cover / Dual-Head Architecture (`f12_gpu_neural_setcover`, 473,953 params, RTX 4060)** — a neural transformer/panel-mixing architecture trained directly on the matched splits (achieving `37.46%` Top-5 exact vs `19.94%`, yet degrading power to `73.84%` Within-3 dB and `5.5320 dB` APL).
   - **Binary Power-Loss Baseline (`f11_synthesis_hgb_panel_slot`)** — (`83.37%` Within-3 dB, `3.0489 dB` APL).
   - **Multi-horizon Anchor Variant (`f15_power_anchors_multihorizon`)** — (`83.74%` Within-3 dB, `2.9659 dB` APL).

---

## 4. Narrowest Defensible Novelty Statement

Based strictly on locked evidence and prior art, this paper **must NOT claim**:
- *"Novel GPS+RGB multimodal beam fusion"* — both Fabiani et al. (2024) and Mollah et al. (2025) combine GPS and vision for DeepSense V2V, and our own confirmatory matched audits (`combined_val_calib_test.csv`, `RGB_CONTRIBUTION_ANALYSIS.md`) show camera inputs fail to consistently improve 5-beam received-power utility under excluded-scenario / cross-block shift and often hurt (`-25.28 pp` alternative-beam success on full-codebook LOSO validation).
- *"SOTA beating external papers numerically across datasets"* — differing codebooks (`64` vs `256`) and split policies invalidate direct cross-paper accuracy comparisons.

The **narrow, scientifically defensible contributions** of this work for IEEE TVT are:
1. **Empirical Diagnosis of the Exact-Accuracy vs. Received-Power Paradox under 256-Beam V2V Candidate Constraints:** Showing cleanly on matched 4-scenario block-isolated partitions that higher exact Top-5 accuracy (`51.37%` for analytic geometry, `37.46%` for GPU neural set-cover `f12`) produces markedly worse outage and average power loss (`5.19 dB` and `5.53 dB` APL) than lower-exactness power-aware shortlists (`19.94%` Top-5 exact, `2.88 dB` APL for `f14`).
2. **Candidate Exclusion vs. Ranking Error Decomposition:** Proving that failures of contiguous 64-beam geometry shortlists stem overwhelmingly from **candidate exclusion** (`3,193 / 19,631` test windows where all 64 in-panel beams miss optimal by `> 3 dB`) caused by cross-panel wraparound, NLoS multipath reflections, and antenna orientation shifts — motivating structured `K=5` cross-panel candidate synthesis (`173`-action shortlist space).
3. **Factorized Regret-Rescue Formulation (`f14_power_aware_f11`):** Learning the *marginal utility* of swapping 1 or 2 base-shortlist slots against structured opposite-panel / empirical-anchor rescues using continuous capped (`15 dB`) power-deficit targets blended with binary (`3 dB`) outage indicators and confidence gating (`~74.9%` GPS fallback), yielding a statistically confirmed **`+4.47 pp` Within-3 dB gain** and **`-1.573 dB` APL reduction** over causal GPS on the locked one-shot test set (`p = 0.0039` exact block sign-flip permutation, holding across all `13/13` LOBO folds).
