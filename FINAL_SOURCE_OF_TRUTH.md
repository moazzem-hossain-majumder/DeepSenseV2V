> **[Current discussion manuscript](paper/deliverables/current/DeepSense-V2V.pdf)** · [Post hoc results and timing limitations](results/review_v3/README.md). This earlier record predates the GPS audit. References below to an active template concern human authoring only. The current manuscript uses PAE for F14.

# Authoritative Source of Truth — Primary IEEE TVT Research Paper vs. Historical Preliminary Studies

**Evidence hierarchy.** F14 is the primary model in VI-A. Tables VII–VIII give development controls and adapted baselines. Section VI-D and [Table IX](paper/TVT/tables/tab9_robust_swap.tex) evaluate guarded beam replacement on reused development data only. The [Table X appendix](paper/TVT/tables/tab10_dhaka.tex) reports paired synthetic stress tests separately. The locked study remains unchanged. See the [author evidence guide](paper/TVT/AUTHOR_EVIDENCE_BRIEF.md).

**Status:** Single Canonical Source-of-Truth Registry (`master`)  
**Target Venue:** *IEEE Transactions on Vehicular Technology (TVT)*  

---

## 1. Executive Resolution of the Competing Narratives

Prior repository revisions left two distinct experimental narratives coexisting without an explicit boundary:
- **Story A (Primary Intended IEEE TVT Paper — Confirmatory):** *Power-Aware Five-Beam Shortlist Selection and Cross-Panel Candidate-Exclusion Rescue in 60 GHz V2V Communications* (`f14_power_aware_f11`), evaluated across zero-overlap `train` (`54,604` windows / `41` blocks), `val` (`16,643` / `11`), `calib` (`14,025` / `11`), and `locked test` (`19,631` / `13`).
- **Story B (Superseded / Preliminary Development Modality Study — Historical):** *Stage 299 Swin Dual-Camera RGB vs. GPS Full-Codebook & K20/K40 Validation Study*, evaluated solely on the `16,643` development `val` windows (`11` blocks, seeds `{7, 13, 42}`), where the prespecified pooled-minus-transfer contrast was inconclusive (`-1.39 pp [-13.01, +8.49]`) and post-hoc decomposition showed RGB reduced alternative-beam recovery by `-25.28 pp`.

### Authoritative Determination
1. **The repository's primary intended IEEE TVT submission is strictly Story A (`f14_power_aware_f11`).**
2. **Story B (`Stage 299` / `V2V_BEAM_FORECASTING_MANUSCRIPT.md` / `paper/TVT/manuscript.{tex,pdf}`) is retired as a standalone primary paper** and preserved read-only strictly as historical research provenance.
3. **Exact Scientific Relationship Permitted in Story A:** Story A does **not** merge Story B's `Stage 299` Swin checkpoints (`seeds 7, 13, 42`, `val`-only) into Story A's confirmatory locked-test tables (`seeds 218, 42, 7` across `val`, `calib`, `test`). Within Story A, camera non-utility is supported directly by Story A's own matched Study V2 control **`f05_rgb_beyond64`** (`87.00%` synchronized 9-frame EfficientNet-B3 RGB vs. `86.97%` training-permuted and `86.91%` eval-shuffled on identical `beyond64` `val` features), with `Stage 299` cited at most in one background sentence noting that full-codebook RGB models likewise failed to improve excluded-scenario alternative-beam survival on development data.

---

## 2. Canonical Specification of the Primary IEEE TVT Paper (Story A)

| Specification Field | Authoritative Definition |
|---|---|
| **Research Question** | How much of the five-beam GPS power deficit at 500 ms comes from candidate exclusion, and how much can substitutions recover at fixed probe count? |
| **Contribution** | Measure recovered exclusions and lost successes jointly. Compare learned substitution with fixed rescue and GPS. Single-exchange bounds apply to true utilities. The dB weights for excluded scenarios 36–39 are 0.65, 1.00, 0.35 and 0.65 respectively. Scenario 37 requires predicted K64 deficit above 1.5 dB. The other folds require predicted exclusion probability above 0.15. All use a 1.5 removal penalty and a 0.005 score margin. See [audit](paper/POWER_GAP_AUDIT.md). |
| **Dataset & Partitions** | DeepSense 6G V2V Scenarios 36, 37, 38, 39 (`104,903` windows / `76` blocks total, zero block/sequence/raw-row overlap): `train` (`54,604` / `41` blk), `val` (`16,643` / `11` blk), `calib` (`14,025` / `11` blk), `locked test` (`19,631` / `13` blk). |
| **Evaluated Frozen Models** | `geometry_contiguous`, `gps_shift9` (base), `const_rescue_1` (S39 concentration control), `beyond64_primary`, `f11_synthesis_hgb_panel_slot` (binary 3 dB), `f12_gpu_neural_setcover` (`473,953`-param GPU neural comparator), **`f14_power_aware_f11` (confirmatory champion)**, `f15_power_anchors_multihorizon` (protocol-listed secondary), and `oracle_173action_ceiling_diag` (non-deployable hindsight diagnostic). Seeds: `{218, 42, 7}`. |
| **Primary Confirmatory Endpoints (Locked Test)** | Equal-scenario-weighted macro **Within-3 dB survival (`84.11%` vs `79.64%` GPS, `+4.47 pp`)** and **Average Power Loss (`2.8843 dB` vs `4.4573 dB` GPS, `-1.5730 dB`)**; secondary: Within-1 dB (`65.73%`), Severe `>10 dB` deficit (`9.80%` vs `15.09%`), Top-5 exact (`19.94%` vs `37.46%` `f12` and `51.37%` `geometry`), Omit-S39 APL (`2.3152 dB` vs `3.5947 dB` GPS and `3.4678 dB` `const_rescue_1`). |
| **Authoritative Evidence Files** | `results/locked_eval_v1/combined_val_calib_test.csv`, `results/locked_eval_v1/{LOCKED_EVAL_REPORT.md,freeze.json,inference_latency.csv,spectral_efficiency.csv,spectral_efficiency_vs_frame.csv,s38_error_buckets.csv,s38_risk_quintiles.csv}`, `results/final_audit/{STATISTICAL_AUDIT_REPORT.md,split_identity_verification.csv,per_block_locked_test.csv,leave_one_block_out_test.csv,ci_sensitivity_audit.csv,claim_to_evidence_map.csv}`. |
| **Human-authoring resources** | `paper/TVT/author_template.tex` (human-author LaTeX shell) + `paper/TVT/tables/tab1..6.tex` + `paper/TVT/figures/fig1..6.pdf` + `paper/TVT/references.bib` (`48` verified entries) + `paper/TVT/AUTHOR_EVIDENCE_BRIEF.md`. **No compiled PDF of `author_template.tex` exists yet until human prose is written and compiled.** |

---

## 3. Complete Document Authority & Disposition Ledger

| File Path | Story | Disposition | Required Interpretation |
|---|---|---|---|
| `FINAL_SOURCE_OF_TRUTH.md` | Story A | **ACTIVE — Canonical Root Registry** | Governs narrative selection and file authority. |
| `FINAL_CLAIM_CONSISTENCY_REPORT.md` | Story A (+ Story B audit) | **ACTIVE — Claim Verification Ledger** | Reconciles every numerical claim, denominator, split, and CI method. |
| `FINAL_MANUSCRIPT_READINESS_REPORT.md` | Story A | **ACTIVE — TVT Writing Blueprint** | Section-by-section outline, mandatory equations, excluded claims, formatting checklist. |
| `FINAL_REPRODUCIBILITY_SCOPE.md` | Story A | **ACTIVE — Reproducibility Boundaries** | Separates Tier A clean-CI checks, Tier B frozen replay, and Tier C raw training. |
| `UPDATED_IEEE_TVT_ACTION_CHECKLIST.md` | Story A | **ACTIVE — Human-Author Action Plan** | Concrete pre-submission steps for the human authors. |
| `README.md` | Story A | **ACTIVE — Public Entry Point** | Synchronized strictly to Story A locked-test results and Tier A/B/C scope. |
| `paper/TVT/author_template.tex` | Story A | **ACTIVE — Sole TVT Submission LaTeX Source** | Blank prose for IEEE TVT Rule 9 compliance; embeds `tab1..6` and `fig1..6`. |
| `paper/TVT/AUTHOR_EVIDENCE_BRIEF.md` | Story A | **ACTIVE — Author Factual Reference** | Verified equations, numbers, and citations for drafting `author_template.tex`. |
| `paper/TVT/TVT_SUBMISSION_CHECKLIST.md` | Story A | **ACTIVE — Pre-Submission Audit** | Table/figure/prohibited-claim verification checklist. |
| `paper/TVT/REFERENCES_VERIFIED.md` & `references.bib` | Story A | **ACTIVE — Verified Bibliography (`48` entries)** | `46` Crossref DOIs + `2` primary benchmark URLs (`src/build_verified_bib.py`). |
| `AUDIT/FINAL_REPOSITORY_AUDIT.md`, `AUDIT/PRIOR_ART_AND_NOVELTY_MATRIX.md`, `AUDIT/F14_POWER_AWARE_VALIDATION.md`, `AUDIT/PHYSICAL_LAYER_DEPLOYMENT_AUDIT.md` | Story A | **ACTIVE — Technical Audit Package** | Forensic, novelty, theoretical/ablation, and PHY/latency audits. |
| `MASTER_CLAIM_EVIDENCE_LEDGER.md` & `FINAL_CLOSEOUT_REPORT.md` | Story A | **ACTIVE — Supporting Summaries** | Consistent with `combined_val_calib_test.csv` (`38` ref count updated/noted to `48`). |
| `FINAL_ANTIGRAVITY_AUDIT.md` | Story A | **ACTIVE — Engineering & Review Signoff** | Post-verification test counts and multi-axis independent reviewer verdict. |
| `paper/V2V_BEAM_FORECASTING_MANUSCRIPT.md` | **Story B** | **HISTORICAL / SUPERSEDED** | Pre-beyond64 AI working draft on `Stage 299` RGB-vs-GPS (`val` only). Banner added. |
| `paper/TVT/manuscript.tex` & `paper/TVT/manuscript.pdf` | **Story B** | **HISTORICAL / SUPERSEDED** | Typeset snapshot of Story B (`Stage 299`). **Not** a build of `author_template.tex`! |
| `IEEE_TVT_FINAL_READINESS.md` | **Story B** | **HISTORICAL / SUPERSEDED** | Old readiness note for Story B (`-1.39 pp` contrast). Superseded by `FINAL_MANUSCRIPT_READINESS_REPORT.md`. |
| `MANUSCRIPT_CONSISTENCY_REPORT.md` | **Story B** | **HISTORICAL / SUPERSEDED** | Old reconciliation note pointing to Story B draft. Superseded by `FINAL_CLAIM_CONSISTENCY_REPORT.md`. |
| `PUBLICATION_CLAIM_MATRIX.md` | **Story B** | **HISTORICAL / SUPERSEDED** | Old `val`-only claim table for `Stage 299` (`seeds 7, 13, 42`). Superseded by `FINAL_CLAIM_CONSISTENCY_REPORT.md`. |
| `COMPLETE_FORENSIC_AUDIT.md` | **Story B** | **HISTORICAL / SUPERSEDED** | Pre-locked-eval forensic audit at commit `c343722` (`val` only). Preserved for provenance. |
| `paper/EXPERIMENT_TRACKER.md`, `paper/AUTONOMOUS_5H_TRACKER.md`, root `STAGE*_AUDIT.md`, `IEEE_REVIEWER_*.md` | Pre-V2 / Story B | **HISTORICAL / SUPERSEDED** | Early exploratory stage logs; never use for publication claims. |
