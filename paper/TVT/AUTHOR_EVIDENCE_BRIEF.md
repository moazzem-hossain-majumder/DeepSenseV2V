# IEEE TVT Human-Author Evidence Brief (Rule 9 Compliant)

## Primary question and evidence

At a 500 ms horizon and five probes, when can replacing a beam recover a success excluded by the 64-candidate GPS pool? Track both recovered and lost successes. The pool boundary alone cannot identify a change of physical panel.

| Role | Comparison and evidence | Limits |
|---|---|---|
| VI-A · Primary | [Locked F14 versus GPS](../../results/locked_eval_v1/combined_val_calib_test.csv), 19,631 windows, 13 blocks. Within 3 dB rises from 79.64% to 84.11%. Mean deficit falls from 4.457 to 2.884 dB and severe misses from 15.09% to 9.80%. | Use equal-scenario means. Exact-hit tradeoffs and the F11 weighting sensitivity belong with these results. |
| VI-B through VI-D · Exploratory | [Guarded replacement](../../results/robust_swap_v1/summary.csv), 16,643 reused validation windows, 11 blocks. Compare each extension to development F14 only. | No fresh calibration or test result for any extension. Earlier constraints and adapted baselines provide context. |
| Appendix · Supplementary | [Dhaka v2](../../results/dhaka_v2/README.md), 32 procedural tracks and eight paired conditions. | Conditional sensitivity to assumed channels, sampling and indexing. The same tracks recur across interventions. |

## Results VI-B author notes for initial development controls

Keep F14 as the primary result in VI-A, the abstract and conclusion. Its locked mean deficit is 2.8843 dB and its within-3-dB rate is 84.11%. Table VII uses **only development validation** for all rows, including its F14 comparator. No extension result exists on calibration or test.

- **Method.** For each F14 seed and history, find 128 nearby GPS trajectories in the three other training scenarios after training-only standardization. For each of five slots consider replacements from the full 256 beams. Keep the original five for the first eight windows per sequence and whenever no admissible replacement strictly reduces empirical mean deficit. The constrained rule allows no increase in training-neighbor misses above 3 or 10 dB. The strict rule also requires at least two additional successes within 3 dB. These conditions apply to neighbor profiles and do not guarantee validation reliability.
- **Tradeoff.** Against 1.955 dB and 90.50% for development F14, the constrained swap reached 1.633 dB and 89.35%. Severe misses fell from 5.14% to 4.47%. Scenario 36 worsened on both mean deficit and within-3-dB success. The unconstrained swap reached 1.630 dB, so the mean reduction cannot be credited to enforcing constraints alone.
- **Sensitivity.** The strict variant reached 1.698 dB and 90.40%. Its paired deficit range includes zero. Average seeds before resampling blocks within scenarios, then weight scenarios equally. All comparisons reuse the same 11 blocks. No variant met every development target. Neighbor lookup adds memory and compute, and the F14 latency estimates exclude it.
- [Protocol](../CONSTRAINED_POWER_V1.md) · [All arms and uncertainty](../../results/constrained_power_v1/summary.csv) · [Per-scenario evidence](../../results/constrained_power_v1/scenarios.csv)

This document supplies the complete verified factual record, physical-layer equations, tables, figure mappings, verified citations, and outstanding human-author items required to draft [author_template.tex](author_template.tex) for **IEEE Transactions on Vehicular Technology** in full compliance with **IEEE TVT Rule 9** (author-written scholarly prose) and **Rule 6** (journal layout).

> **IEEE TVT Rule 9 & Canonical Story A Note:** Existing files [manuscript.tex](manuscript.tex), `manuscript.pdf`, and [V2V_BEAM_FORECASTING_MANUSCRIPT.md](../V2V_BEAM_FORECASTING_MANUSCRIPT.md) belong to the retired preliminary `Stage 299` RGB-vs-GPS `val`-only study (**Story B**, see [README.md](README.md) and [FINAL_SOURCE_OF_TRUTH.md](../../FINAL_SOURCE_OF_TRUTH.md)) and are **not** builds of [author_template.tex](author_template.tex). Do **not** submit AI-generated prose in place of author-written text. Write each section independently in [author_template.tex](author_template.tex) using the verified Story A (`f14_power_aware_f11`) facts below and disclose AI code/analysis/plotting assistance accurately in the Acknowledgment.

---

## 1. Core Verified Story (Three Defensible Contributions)

1. **Candidate Exclusion Dominates V2V 5-Beam Failures:**
   - Across `16,643` validation windows (S36–S39), `1,949 / 2,235` misses of the within-$K_{64}$ learned GPS predictor (`gps_shift9`, `84.80%` within-3 dB, `4.597 dB` APL) had **no beam within 3 dB anywhere in $K_{64}$**.
   - Adding synchronized 9-frame EfficientNet-B3 front/rear RGB features (`f05_rgb_beyond64`, `87.00%`) matched training-permuted RGB (`86.97%`) and evaluation-shuffled RGB (`86.91%`), with little observed separation on these development windows.
2. **Exact-Beam Accuracy vs. Signal-Power Paradox (Confirmed Out-of-Sample on Locked Test):**
   - On Locked Test (`19,631` windows / `13` unseen blocks), GPU `PanelMixNet` (`f12_gpu_neural_setcover`) nearly doubled Top-5 exact accuracy over GPS-anchored trees (**`37.46%`** vs `19.94%`; `41.47%` vs `20.63%` on Val), and analytic `geometry_contiguous` reached **`51.37%`** Top-5 exact (`54.79%` Val), yet both suffered severe communication power degradation (`73.84%` / `5.532 dB` APL for `f12`; `72.94%` / `5.189 dB` APL for `geometry`).
   - By contrast, power-aware factorized substitution (`f14_power_aware_f11`, scoring $4 \times 64$ panel-structured + circular + scenario-balanced anchor candidates using continuous capped-15 dB slot-loss and rescue targets) kept Top-5 exact modest (**`19.94%`**) while achieving the **highest measured coverage among predictive policies (`84.11%` Within-3 dB)**, **lowest APL (`2.884 dB`)**, and **lowest severe `>10 dB` deficit rate (`9.80%`)** on Locked Test.
   - **VI-C.** Use the [adapted controls](../../results/published_controls_v1/README.md) on development only. Report the KNN exact-hit advantage and uncertainty in mean loss. See the [review](../../AUDIT/INDEPENDENT_ADVERSARIAL_REVIEW.md) for weighting sensitivity and provenance limits. The receipt cannot date preregistration. Distinguish 97.49% of gains from 31.17% of exclusions recovered.
3. **Audit & Simple-Control Rigor (S39 Beam 32/33 Trap vs. Leave-One-Scenario-Out Robustness):**
   - In validation, `86.49%` of Scenario 39 windows fell in `{32, 33}`; a zero-context constant 1-beam lookup (`const_rescue_1`) artificially hit `90.49%` macro on Val (`93.98%` on Calib) but degraded omit-S39 performance (`-0.80 pp` vs GPS on Val) and dropped to `80.35%` (`3.898 dB` APL) on Locked Test.
   - Champion `f14_power_aware_f11` outperformed both `gps_shift9` (`+4.47 pp`, 95% CI `[+2.18, +5.94]`; `-1.573 dB` APL, CI `[-1.875, -0.786]`, exact $2^{13}$ sign-flip `p = 0.00391`, all `13/13` LOBO folds `[-1.736, -1.095] dB`) and `const_rescue_1` (`+3.76 pp`, CI `[+2.65, +5.11]`; `-1.014 dB` APL, CI `[-1.201, -0.683]`, sign-flip `p = 0.00879`, `13/13` LOBO folds) across **all 4 leave-one-scenario-out folds** on Locked Test (`loso_gps_min = +3.24 pp`, `loso_ctrl_min = +1.31 pp`). Against its binary comparator `f11`, `f14` lowered APL by `-0.165 dB` (bootstrap CI `[-0.224, -0.022]`, sign-flip `p = 0.00586`, `13/13` LOBO folds `[-0.201, -0.040] dB`; `+0.74 pp` Within-1 dB, CI `[+0.10, +0.99]`), while equal-block parametric Student-$t$ (`df=12`) spans `-0.099 dB [-0.225, +0.027]` under different weighting (`S39 B12` `-0.770 dB` vs 3 ceiling `0.000 dB` ties) — disclose both transparently.
4. **Mathematical Justification (Propositions 1–3, [AUDIT/F14_POWER_AWARE_VALIDATION.md](../../AUDIT/F14_POWER_AWARE_VALIDATION.md)):**
   - **Prop. 1:** Capped best-of-5 utility $U_C(S; P) = \max_{b \in S}[C - (P^\star - P(b))]_+$ ($C=15\text{ dB}$) is 1-rank Facility-Location monotone submodular.
   - **Prop. 2** gives a counterexample with 2.216 dB excess capped deficit. It does not explain the observed model ordering causally.
   - **Prop. 3** bounds true single-swap utility. Pair removal, weighting and gates are empirical choices. The dB weights for excluded scenarios 36–39 are 0.65, 1.00, 0.35 and 0.65 respectively. Scenario 37 requires predicted K64 deficit above 1.5 dB. The other folds require predicted exclusion probability above 0.15. All use a 1.5 removal penalty and a 0.005 score margin. See [power audit](../POWER_GAP_AUDIT.md).

---

## 2. Exact Numerical Summary Linked to Frozen Artifacts

Source: [combined_val_calib_test.csv](../../results/locked_eval_v1/combined_val_calib_test.csv), [LOCKED_EVAL_REPORT.md](../../results/locked_eval_v1/LOCKED_EVAL_REPORT.md)

| Metric (`f14_power_aware_f11` vs Baselines) | Val (16,643 / 11 blk) | Held-Out Calib (14,025 / 11 blk) | Locked Test (19,631 / 13 blk) |
|---|---:|---:|---:|
| `f14` Within-3 dB (%) | **90.50%** | **93.94%** | **84.11%** |
| `gps_shift9` Within-3 dB (%) | 84.80% | 89.16% | 79.64% |
| `const_rescue_1` Within-3 dB (%) | 90.49% | 93.98% | 80.35% |
| `f14` APL (dB) / `gps_shift9` APL (dB) | **1.955** / 4.597 | **1.390** / 2.905 | **2.884** / 4.457 |
| `f14` $\Delta$APL vs GPS [95% Block CI] | -2.642 [-3.599, -0.879] | -1.515 [-2.446, -0.184] | **-1.573 [-1.875, -0.786]** |
| `f14` $\Delta$APL vs Ctrl [95% Block CI] | -0.841 [-1.522, +0.325] | +0.019 [-0.298, +0.237] | **-1.014 [-1.201, -0.683]** |
| `f14` Omit-S39 APL (S36–S38) vs GPS | **1.763** vs 3.294 | **1.418** vs 2.287 | **2.315** vs 3.595 |
| `f14` Severe `>10 dB` misses (%) | **5.14%** | **3.96%** | **9.80%** |

---

## 3. Verified Physical-Layer Math (Mandatory Check Before Prose Writing)

- **Small-scale Doppler channel coherence time** at $f_c = 60\text{ GHz}$, $v = 30\text{ m/s}$, $c = 3 \times 10^8\text{ m/s}$:
  $$T_c \approx \frac{c}{2 f_c v} = \frac{3 \times 10^8}{2 \times 60 \times 10^9 \times 30} = 8.33 \times 10^{-5}\text{ s} = 83.3~\mu\text{s}.$$
  *(Never quote the erroneous historical `4.16 ms` calculation.)*
- **Distinguish clearly:** $T_c = 83.3~\mu\text{s}$ governs small-scale carrier-phase fading, whereas 5-beam directional shortlist forecasting operates on **macroscopic geometric beam alignment / spatial dwell**, over nominal `t+5` (`~0.5 s`) prediction horizons using causal `1.6 s` kinematic windows.
- **Analytical probing arithmetic (clearly labeled as illustrative assumptions, NOT hardware measurements):** Under an illustrative single-RF-chain serial schedule with $100~\mu\text{s}$ per beam probe inside a $20\text{ ms}$ management interval ($2.5\%$ overhead for $K=5$), Locked Test effective spectral efficiency at $\gamma_0 = 10\text{ dB}$ is **`2.831 bps/Hz`** for `f14` (`gps_shift9`: `2.677`, `f12`: `2.568`, serial $K=64$: `2.041`, exhaustive $K=256$: `0.000`), and at $\gamma_0 = 15\text{ dB}$ is **`4.218 bps/Hz`** for `f14` vs. **`3.985 bps/Hz`** (`gps_shift9`), **`3.822 bps/Hz`** (`f12`), **`2.998 bps/Hz`** (serial $K=64$ taking $6.4\text{ ms}$), and **`0.000 bps/Hz`** (exhaustive 256-beam sweep taking $25.6\text{ ms} > 20\text{ ms}$), per [spectral_efficiency.csv](../../results/locked_eval_v1/spectral_efficiency.csv) and [spectral_efficiency_vs_frame.csv](../../results/locked_eval_v1/spectral_efficiency_vs_frame.csv).
- **Measured Inference Latency & Footprint (Fold-36 single seed, honest edge trade-off):** On batched workloads (`B=512`), `f14` runs in **`0.372 ms/window`** on CPU (`24.48 MB` across 100 HGB + 5 ET estimators, GPS-only). For unbatched single-frame (`B=1`) Python dispatch, unmodified `f14` takes **`147.39 ms`** vs. **`13.43 ms`** (`gps_shift9`), **`17.98 ms`** (`f12` CPU, `2.46 MB`), and **`24.63 ms`** (`f12` CUDA GPU) — highlighting vectorized/compiled tree export as straightforward future engineering ([inference_latency.csv](../../results/locked_eval_v1/inference_latency.csv)).
- **Scenario 38.** Severe deficit rates from Q1 to Q5 were 0.72%, 0.90%, 17.30%, 38.23% and 27.84%. The pattern is nonmonotonic. These [associations](../../results/locked_eval_v1/s38_risk_quintiles.csv) cannot diagnose physical obstruction or establish calibrated risk.

---

## 4. IEEE TVT Rule 6 & Submission Checklist (Outstanding Human Items)

- **Class & Limits:** `IEEEtran` (`10pt,journal,letterpaper`), max **14 pages** including references and author biographies for initial regular TVT submission; single-column title/abstract/keywords + double-column body.
- **Local build.** Tectonic builds the evidence template. Review the final page count and bibliography after adding the human-authored sections.
- **Human Author Sign-Off Items Remaining:**
  1. Finalize manuscript title, verified author list, author order, affiliations, and corresponding-author email.
  2. Independently author the scholarly prose across Sections I–VIII inside [author_template.tex](author_template.tex) using the verified tables (`tab1..6`) and figures (`fig1..6`).
  3. Complete the transparent AI-use statement in the Acknowledgment (e.g., engineering/experimentation/plotting assistance by Antigravity/Codex).
  4. Compile PDF and verify `<= 14` pages, typography, and citation alignment against [references.bib](references.bib) (**48 verified entries** cataloged in [REFERENCES_VERIFIED.md](REFERENCES_VERIFIED.md)).

## VI-C and VI-D · Adapted baselines and guarded replacement

Use the [selective swap study](../../results/robust_swap_v1/README.md) for comparator adaptations. Cite the [position encoder preprint](https://arxiv.org/pdf/2602.13606) separately from the conference version. No direct comparison with complete published systems is available.

- **Decision.** Score 1,255 replacements against the initial F14 set. Veto any swap that breaks a 3 or 10 dB threshold on any of 128 training neighbors. For mean reduction g in capped deficit, require 0.98g − 0.30 > 0. The 2% contamination assumption is a design choice. It gives no field guarantee.
- **Effect.** Development loss decreased from 1.955 to 1.690 dB. The paired difference was −0.265 dB [−0.447, −0.045]. Coverage changed from 90.50% to 90.66%, a difference of +0.156 points [−0.547, +0.627]. Coverage fell in S36 and S38. Neither improved coverage nor noninferiority is established.
- **Attribution.** The post-hoc threshold-only control achieved 1.691 dB. Adding the veto reduced destroyed successes from 1.167% to 0.891% of windows but raised severe misses from 4.49% to 4.56%. The earlier constrained method had lower loss at 1.633 dB with lower coverage of 89.35%.

## Appendix · Synthetic stress tests

Exclude the [original sparse exports](../../results/robust_swap_v1/simulation.json). Table X uses [new 10 Hz simulations](../../results/dhaka_v2/summary.csv). Average seeds and folds within track before paired resampling. Reference geometry led at 0.400 dB versus 1.132 dB for F14. Under 2 m GPS error the guarded swap lowered F14 loss from 14.205 to 10.812 dB, while its coverage remained only 41.81%. Under +7° mounting error the same swap raised loss from 1.898 to 2.640 dB. Report both directions. Preserve independent real-drive replication as an open limitation.
