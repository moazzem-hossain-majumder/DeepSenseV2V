# Power-Aware Method Validation & Mathematical Theory (`f14_power_aware_f11`)

**Status:** Authoritative Scientific & Theoretical Method Audit  
**Sources Verified:** `src/study_v3_f14_power.py`, `src/study_v3_f11.py`, `tests/test_f14_synthetic.py`, `results/locked_eval_v1/combined_val_calib_test.csv`, `results/locked_eval_v1/inference_latency.csv`, `results/final_audit/{per_block_locked_test,leave_one_block_out_test,ci_sensitivity_audit}.csv`.

---

## 1. Theoretical Foundation: Submodular Facility-Location Utility & Discrete Matroid-Exchange Bounds

To establish precisely what is mathematically distinct in `f14_power_aware_f11` beyond standard tabular ensemble engineering, let $\mathcal{B} = \{0, \dots, 255\}$ denote the $4 \times 64$ multi-panel V2V beam codebook, $P(b) \in \mathbb{R}$ the future received dB power of beam $b$ at horizon $t + \Delta t$, $P^\star = \max_{b \in \mathcal{B}} P(b)$, and define the **capped shortlist power utility** (negative capped regret) for any subset $S \subseteq \mathcal{B}$ of probe budget $|S| = K = 5$:
$$U_C(S; P) \triangleq C - \min\!\Big(C,\; P^\star - \max_{b \in S} P(b)\Big) = \max_{b \in S} \tilde{P}_C(b), \qquad \tilde{P}_C(b) \triangleq \big[C - (P^\star - P(b))\big]_+,$$
with cap $C = 15.0\text{ dB}$ in `f14` (`CAP_DB = 15.0`) and survival indicator $U_{3\text{dB}}(S; P) = \mathbb{I}[\max_{b \in S} P(b) \ge P^\star - 3]$ in `f11`. All three propositions below are machine-verified in `tests/test_f14_synthetic.py::test_submodular_facility_location_and_exchange_bounds`.

### Proposition 1 (1-Rank Facility-Location Monotone Submodularity)
For every realization $P \in \mathbb{R}^{256}$, $S \mapsto U_C(S; P)$ is a 1-rank Facility-Location set function (`\max_{b \in S} \tilde{P}_C(b)` with $\tilde{P}_C(b) \ge 0$), and is therefore **monotone non-decreasing and submodular** on $2^{\mathcal{B}}$. By linearity of conditional expectation, the Bayes shortlist objective $\bar{U}_C(S \mid x) \triangleq \mathbb{E}[U_C(S; P) \mid x]$ is likewise monotone submodular under uniform matroid constraint $|S| \le K$.

### Proposition 2 (Bayes-Inconsistency of Exact-Beam Posterior Top-$K$ on Multi-Panel Channels)
Standard classification / softmax beam predictors (`geometry_contiguous`, `f12`, Fabiani et al., Mollah et al.) maximize the **modular (additive)** objective $\sum_{b \in S} \mathbb{P}(b = b^\star \mid x)$. Consider a 2-panel bimodal V2V channel where with probability $1 - \epsilon$ ($\epsilon = 0.15$) the LoS lobe lies on Panel 0 across $K=5$ correlated adjacent beams sharing peak power within $\delta = 0.2\text{ dB}$ (each uniquely optimal with probability $(1-\epsilon)/K = 0.17$), and with probability $\epsilon = 0.15 < (1-\epsilon)/K$ an NLoS reflection or vehicle turn shifts the peak to Panel 2 (`beam 128`, with Panel 0 attenuated by $\ge C = 15\text{ dB}$):
- **Bayes-Optimal Exact Posterior Top-$5$** selects $S_{\text{top}K} = \{0,1,2,3,4\}$ (since $0.17 > 0.15$), achieving **higher exact Top-5 accuracy** ($1 - \epsilon = 85\%$), yet incurring expected capped power regret **$\epsilon C = 2.25\text{ dB}$** ($15\%$ severe outage).
- **Submodular Shortlist Maximization** evicts one redundant main-lobe neighbor for the cross-panel rescue candidate $S_{\text{sub}} = \{0,1,2,3,128\}$, yielding **lower exact Top-5 accuracy** ($\frac{4}{5}(1-\epsilon) + \epsilon = 83\% < 85\%$) while collapsing expected regret to **$\frac{1-\epsilon}{K}\delta = 0.034\text{ dB}$** ($0\%$ severe outage).

This theorem proves mathematically why optimizing exact Top-5 accuracy (`geometry_contiguous` `51.37%`, GPU `f12` `37.46%`) degrades communication power loss (`5.189 dB` and `5.532 dB` APL) relative to `f14` (`19.94%` exact Top-5, `2.884 dB` APL).

### Proposition 3 (Exact Pointwise 1-Exchange Discrete-Derivative Sandwich & Superadditive 2-Exchange Risk)
Directly optimizing over $\binom{256}{5} = 8{,}809{,}549{,}056$ subsets from noisy tabular trajectories is ill-conditioned. Around the causal kinematic shortlist $S_0 = \{b_1, \dots, b_5\}$ (`gps_shift9`), `f14_db_targets` (`src/study_v3_f14_power.py:48-77`) defines:
- **Backward Slot-Removal Derivative (`slot_loss_db`):** $L_k(P) \triangleq U_C(S_0; P) - U_C(S_0 \setminus \{b_k\}; P) \ge 0$ ($5$ targets; positive for *at most one* uniquely dominant slot in $S_0$, identically $0$ for all redundant slots).
- **Forward Candidate-Rescue Derivative (`resc_db`):** $G_c(P) \triangleq U_C(S_0 \cup \{c\}; P) - U_C(S_0; P) \ge 0$ ($32$ single candidates $c \notin K_{64}$ and $13$ cross-panel pairs).

1. **Exact Pointwise 1-Exchange Sandwich (`160` single-slot actions $S'_{k,c} = (S_0 \setminus \{b_k\}) \cup \{c\}$):** For **every** $P \in \mathbb{R}^{256}$, slot $k \in \{1,\dots,5\}$, and candidate $c \notin S_0$:
   $$G_c(P) - L_k(P) \;\le\; U_C(S'_{k,c}; P) - U_C(S_0; P) \;\le\; G_c(P),$$
   with exact equality $\Delta U_C = G_c(P)$ whenever $G_c(P) > 0$, and $\Delta U_C \ge -L_k(P)$ whenever $G_c(P) = 0$. Factorizing `160` swap actions into `5 + 32 = 37` marginal regressors therefore optimizes a **provable variational lower bound** $\mathbb{E}[G_c - L_k \mid x] \le \mathbb{E}[\Delta U_C(S'_{k,c}) \mid x]$.
2. **Superadditivity of 2-Slot Eviction (`13` pair actions):** By submodularity of $U_C$, simultaneous 2-slot removal loss is **superadditive**: $U_C(S_0; P) - U_C(S_0 \setminus \{b_{k_1}, b_{k_2}\}; P) \ge L_{k_1}(P) + L_{k_2}(P)$ (strictly greater when $b_{k_1}, b_{k_2}$ co-dominate $S_0$, where $L_{k_1} = L_{k_2} = 0$ yet joint removal loses up to $C = 15\text{ dB}$). This directly justifies why `score_action_matrix` (`src/study_v3_f11.py:173-177`) restricts 2-slot eviction exclusively to the two highest-rank tail slots (`far`) of `order`, penalizes removal asymmetrically via $\lambda = 1.5 > 1$, requires positive margin $\tau = 0.005$, and gates execution on out-of-window exclusion risk $\widehat{\mathbb{P}}(\mathrm{excl}_{64} \mid x) > 0.15$.

---

## 2. Implementation & Data-Hygiene Audit (`src/study_v3_f14_power.py`, `src/study_v3_f11.py`)

1. **173-Action Space & 5-Unique-Beam Guarantee:** `f11_build_action_sets` generates `160` single-slot swaps (`32` out-of-$K_{64}$ singles × `5` base slots) + `13` two-slot cross-panel pair swaps (`173` modification actions) plus the gated fallback `base`. Because every candidate $c$ is masked outside $K_{64}$ (`allowed` excludes `order`, and pairs enforce `b1 != b2`) while $S_0 \subset K_{64}$ has 5 distinct elements, **every returned shortlist is guaranteed to contain 5 strictly unique beam indices in $\{0,\dots,255\}$** (verified across all `19,631` test windows in `src/locked_eval_v1.py:703-704` and synthetically in `tests/test_f14_synthetic.py`).
2. **Training-Only Anchor Mining & Inner 2-Scenario Cross-Fitting:**
   - Outer scenario models mine 8 scenario-balanced out-of-$K_{64}$ anchors strictly on the 3 included training scenarios (`mine_anchors(..., mode="scenario_balanced")`).
   - Hyperparameter selection (`joint_w50_ex15`: $w_{\text{dB}} = 0.50, \lambda = 1.5, \gamma = 0.15, \tau = 0.005$) used inner cross-fitting over $\binom{4}{2} = 6$ pairs of scenarios (`src/study_v3_f11.py:200-205`), mining anchors strictly inside each 2-scenario inner training fold. Neither `calib` (`14,025` windows) nor `test` (`19,631` windows) was ever accessed during anchor mining, feature scaling, or config selection.
3. **Exclusion Gate & Safe Causal GPS Fallback:** All sequence warm-up positions (`pos_in_seq < 8`) are forced identically to `gps_shift9`, and windows with $\hat{p}_{\mathrm{excl}} \le 0.15$ remain on `gps_shift9` (`74.91%` fallback rate on locked test).

---

## 3. Matched Empirical Validation: Continuous `15 dB` (`f14`) vs. Binary `3 dB` (`f11`)

| Partition | Method | Within-1 dB (%) | Within-3 dB (%) | APL (dB) | Sev >10 dB (%) | `f14 − f11` Δ3 dB [95% Boot CI] | `f14 − f11` ΔAPL [95% Boot CI] |
|---|---|---:|---:|---:|---:|---|---|
| **Val (dev, 11 blk)** | `f11` / `f14` | 66.06 / **66.58** | 90.11 / **90.50** | 2.0861 / **1.9549** | 5.56 / **5.14** | `+0.39 pp` | `-0.1312 dB` |
| **Calib (locked, 11 blk)** | `f11` / `f14` | 78.25 / **78.30** | 93.83 / **93.94** | 1.4329 / **1.3902** | 4.05 / **3.96** | `+0.11 pp` | `-0.0427 dB` |
| **Test (locked, 13 blk)** | `f11` / **`f14`** | 65.00 / **65.73** | 83.37 / **84.11** | 3.0489 / **2.8843** | 10.39 / **9.80** | **`+0.74 pp` `[+0.12, +0.99]`** | **`-0.1646 dB` `[-0.224, -0.022]`** |

### Why Equal-Block Student-$t$ (`df = 12`) Crosses Zero on `f14` vs. `f11` (`[-0.2247, +0.0274] dB`)
In `results/final_audit/ci_sensitivity_audit.csv`, `f14 − f11` excludes zero under stratified paired block bootstrap (`[-0.2242, -0.0223] dB`), exact $2^{13} = 8{,}192$ sign-flip permutation (`p = 0.00586`), and all `13/13` LOBO macro folds (`[-0.2006, -0.0404] dB`), yet its **equal-block Student-$t$ interval (`df=12`) spans `-0.0986 dB [-0.2247, +0.0274]`**.
- **Exact mathematical reason (`per_block_locked_test.csv`):** Block-level differences $\Delta\text{APL}_b$ across the 13 blocks are **heavily skewed and heteroscedastic**: 3 near-ceiling blocks (`S36 B16/B17`, `S39 B14`, where `gps_shift9 >= 99.2%`) have $\Delta\text{APL}_b \equiv 0.000\text{ dB}$; 9 blocks show improvements (`-0.004` to `-0.770 dB`, led by large `S39 B12`, $n=2{,}431$, `-0.770 dB` and `S37 B18`, $n=1{,}495$, `-0.149 dB`); and 1 block (`S37 B17`, $n=1{,}309$) is `+0.026 dB`. Treating a `374`-window block (`S39 B13`), ceiling `0.000 dB` blocks, and a `2,431`-window block equally under a Gaussian `t_{12}` tail inflates the parametric SE (`0.0578 dB × 2.179 = ±0.126 dB`) around a down-weighted unweighted block mean (`-0.0986 dB` vs scenario-macro `-0.1646 dB`), whereas exact distribution-free sign-flip (`9` wins, `1` tiny loss, `3` ties -> `p = 0.00586`) reflects the consistent directional dominance. Both intervals must remain disclosed in the manuscript.

---

## 4. Rescue Yield, Cross-Seed Stability, Scenario Dependence & Complexity

- **Rescue Precision (`19,631` test windows, `3,193` excluded outside $K_{64}$):** `f14` rescues **`995.3 / 3,193` (`31.2%`)** excluded misses (`1,021.0` total gains vs `120.0` losses, **`8.5 : 1` gain/loss ratio**), versus `const_rescue_1` (`391` rescues / `309` losses) and neural `f12` (`347.3` rescues / `1,521.0` losses).
- **Omit-S39 & Hard S38 Block 22:** Even omitting Scenario 39 entirely, `f14` achieves **`2.3152 dB` APL** (`f11`: `2.3544`, `beyond64`: `2.6059`, `const_rescue_1`: `3.4678`, `gps_shift9`: `3.5947`). Across 3 seeds (`218, 42, 7`), test Within-3 dB SD is **`0.11 pp`** (`84.25% / 84.07% / 84.00%`) and APL SD is **`0.059 dB`**. On hard `S38 Block 22` ($n=2{,}804$), `f14` lifts 3 dB survival from `40.09%` (`10.44 dB` APL) to `45.30%` (`7.98 dB` APL), leaving severe close-range urban NLoS blockage only partially solved.
- **Compute Trade-off:** `164,511` tree nodes (`24.48 MB`/seed); batched `B=512` runs in `0.372 ms/window`, whereas sequential Python `sklearn` dispatch at `B=1` takes **`147.39 ms`**, requiring C++/ONNX compilation or single-model distillation before `< 20 ms` real-time frame execution.
