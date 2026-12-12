# IEEE TVT Submission Readiness & Evidence Checklist

- [ ] Lead with locked F14 versus GPS. Separate the development controls in VII–VIII from the guarded extension in Table IX. Use development F14 for all post-lock differences.
- [ ] Include the threshold-only ablation and the paired coverage interval spanning zero. Keep the 2% contamination assumption explicit.
- [ ] Reserve Table X for the synthetic appendix. Include the reference geometry advantage, noisy GPS and mounting-error contrasts, and the absence of independent drives.
- [ ] Regenerate Table VII with `python -m src.render_power_extension`, remove the preview bibliography command once author citations are present, then compile and inspect the completed human manuscript.

**Target Venue:** IEEE Transactions on Vehicular Technology (TVT)  
**Authoritative Evidence Sources:**
- [`results/locked_eval_v1/combined_val_calib_test.csv`](../../results/locked_eval_v1/combined_val_calib_test.csv)
- [`results/locked_eval_v1/inference_latency.csv`](../../results/locked_eval_v1/inference_latency.csv)
- [`results/locked_eval_v1/spectral_efficiency.csv`](../../results/locked_eval_v1/spectral_efficiency.csv)
- [`results/final_audit/STATISTICAL_AUDIT_REPORT.md`](../../results/final_audit/STATISTICAL_AUDIT_REPORT.md)
- [`AUDIT/FINAL_REPOSITORY_AUDIT.md`](../../AUDIT/FINAL_REPOSITORY_AUDIT.md)

---

## 1. Human-Authorship & IEEE AI-Use Policy Notice

`paper/TVT/author_template.tex` intentionally keeps the Title, Authors, Abstract, Keywords, and prose of Sections I–VII blank/comment-scaffolded so the **human authors independently write and approve every sentence of the submitted manuscript**, in strict compliance with IEEE TVT publication ethics and AI disclosure rules. No AI-drafted `manuscript.tex` or historical summary should be submitted verbatim without independent human authorship and compliance review.

---

## 2. Section-by-Section Authoritative Evidence Map

| Manuscript Section | Authoritative Data / Audit Source | Linked Figures & Tables | Verified Numbers & Boundary Conditions |
|---|---|---|---|
| **Abstract & Contributions** | `combined_val_calib_test.csv`, `claim_to_evidence_map.csv` | `tab1_locked_main.tex`, `fig1_method_ladder.pdf` | Locked test (`19,631` windows / `13` blocks): `f14` `84.11%` Within-3 dB, `2.8843 dB` APL, `9.80%` sev vs `gps_shift9` (`79.64%`, `4.4573 dB`, `15.09%`). |
| **Related Work** | `REFERENCES_VERIFIED.md`, `PRIOR_ART_AND_NOVELTY_MATRIX.md` | `references.bib` (`48` entries) | Distinguish `64`-beam random-split baselines (e.g., Mollah et al., GLOBECOM 2025), visual world-models (`BeamWorld` 2026, `CMGF-V2V` 2026), and LiDAR CLBP (Gao et al., TMC 2026) from our matched `256`-beam block-isolated protocol (`tab1`, `fig2`). |
| **System Model & PHY Timing** | `PHYSICAL_LAYER_DEPLOYMENT_AUDIT.md`, `PHYSICAL_LAYER_CORRECTIONS.md` | `fig5_spectral_efficiency.pdf`, `tab5_complexity_latency.tex` | Distinguish small-scale $T_c = 83.3\ \mu\text{s}$ ($60\text{ GHz}, 30\text{ m/s}$) from spatial beam coherence ($29\text{--}175\text{ ms}$) and *analytical* `100 us/probe` overhead assumption. |
| **Dataset & Protocol** | `split_identity_verification.csv`, `LOCKED_EVAL_PROTOCOL_V1.md` | — | Zero overlap in blocks, sequences, input rows, or targets across `train` (`54,604/41`), `val` (`16,643/11`), `calib` (`14,025/11`), `test` (`19,631/13`). |
| **Methodology (`f14`, `f11`, `f12`, Controls)** | `F14_POWER_AWARE_VALIDATION.md`, `src/study_v3_f14_power.py` | `tab3_controls_and_ablations.tex`, `tab4_study_progression.tex` | 173 templates, possibly duplicate or infeasible. Report dB weights 0.65/1.00/0.35/0.65 for S36–39 and the S37 deficit gate. Compare policies without causal attribution. |
| **Main Results & Per-Block / LOBO** | `combined_val_calib_test.csv`, `per_block_locked_test.csv`, `leave_one_block_out_test.csv` | `tab1`–`tab2`, `tab6_per_block_lobo.tex`, `fig1`–`fig4` | Exact-accuracy vs power paradox (`f12`: `37.46%` Top-5 vs `73.84%` 3 dB, `5.53 dB` APL); `13/13` LOBO folds hold `Δ3dB ∈ [+3.30, +5.16] pp`, `ΔAPL ∈ [-1.74, -1.09] dB`. |
| **Statistical Sensitivity** | `ci_sensitivity_audit.csv`, `STATISTICAL_AUDIT_REPORT.md` | `tab6_per_block_lobo.tex` | Against `gps` & `ctrl`, block bootstrap (`B=4000`), `df=12` Student-t, exact `2^13` sign-flip (`p=0.0039`), & LOBO all exclude 0. Against `f11`, bootstrap/sign-flip (`p=0.0059`)/LOBO exclude 0 while equal-block `df=12` t crosses 0 (`[-0.225, +0.027] dB`). |
| **Failure & Cost Diagnostics** | `s38_error_buckets.csv`, `s38_risk_quintiles.csv`, `inference_latency.csv` | `fig5_spectral_efficiency.pdf`, `fig6_s38_diagnostics.pdf`, `tab5` | Explicitly report `f14` CPU `B=1 = 147.39 ms` (`B=512 = 0.372 ms/win`), S38 hard Block 22 (`45.30%` 3 dB), and oracle ceiling (`95.00%`, `0.9975 dB`) strictly as hindsight diagnostic. |

---

## 3. Table & Figure Integrity Verification

The primary package contains six figures and Tables I–VI. Check those with `tests/test_paper_assets.py`. Follow the [directory guide](README.md) to regenerate development Tables VII–IX and synthetic Table X.
- `tab1_locked_main.tex`: Main 9-method comparison across Val / Calib / Locked Test.
- `tab2_per_scenario_loso.tex`: Per-scenario (S36–S39), `omit39`, and 4-fold LOSO minimum checks.
- `tab3_controls_and_ablations.tex`: Matched controls (`const_rescue_1`, `f11`, `f15`, RGB null control).
- `tab4_study_progression.tex`: Historical V1–V4 validation progression (clearly separated from locked test).
- `tab5_complexity_latency.tex`: End-to-end `B=1` vs `B=512` latency and parameter/node counts (`hardware_env.json`).
- `tab6_per_block_lobo.tex`: Complete 13-block 3-seed-mean test table + 13-fold LOBO summary (replaces single-seed `test_blocks.csv` limitation).
- `fig1`–`fig6` (`.png` + `.pdf`): High-resolution plots derived deterministically from saved CSVs.

---

## 4. Prohibited Claims Check (Must Pass Before Submission)

- [ ] **No Oracle Misrepresentation:** `oracle_173action_ceiling_diag` (`95.00%` 3 dB, `0.9975 dB` APL) is labeled strictly as a hindsight upper-bound diagnostic requiring all 256 beam powers.
- [ ] **No Fake RF Latency / Throughput:** `100 us/probe`, `0.5 ms` sweep, and `spectral_efficiency.csv` are labeled strictly as analytical IEEE 802.11ad/ay models, NOT hardware SDR/RF measurements.
- [ ] **Explicit `B=1` vs `B=512` Compute Distinction:** `147.39 ms` single-frame Python/sklearn CPU latency is disclosed openly alongside `0.372 ms/win` batched throughput.
- [ ] **No Overstated Bootstrap Independence:** Never imply `4,000` bootstrap iterations create `4,000` independent recording blocks; explicitly state `13` unseen blocks (`3, 3, 4, 3`) across DeepSense 6G Scenarios 36–39 (`US real-world V2V testbed`).
- [ ] **No External Generalization Claim:** State explicitly that unseen-city / new-vehicle-fleet generalization remains unverified without an external dataset.
- [ ] **Human-Authored IEEEtran Compile:** Compile `paper/TVT/author_template.tex` + `references.bib` with zero undefined references, zero overfull table overflows on `tab1`–`tab10`, and completed IEEE AI-use disclosure statement if required by TVT at submission time.
