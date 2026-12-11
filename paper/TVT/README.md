# `paper/TVT/` Directory Guide — Active Submission Source vs. Historical Archive

To prevent any confusion between the active IEEE Transactions on Vehicular Technology (TVT) submission package (**Story A: `f14_power_aware_f11` Power-Aware 5-Beam Shortlist Selection**) and the earlier preliminary RGB-vs-GPS modality study (**Story B: Stage 299 Swin Development Study**), observe the strict file roles below:

## 1. Active IEEE TVT Submission Package (Story A — USE THESE FILES)
- **`author_template.tex`** — **SOLE active LaTeX manuscript source** for IEEE TVT submission. Contains verified `\input{tables/tab1..6.tex}` and `\includegraphics{fig1..6.pdf}` placements, with scholarly prose left blank for independent human authoring under IEEE TVT Rule 9. *(Note: No compiled PDF of `author_template.tex` is checked into Git yet because human prose has not yet been written and compiled via Overleaf / TeX Live.)*
- **`AUTHOR_EVIDENCE_BRIEF.md`** — Verified factual brief, physical-layer math, Propositions 1–3, and exact Val / Held-Out Calib / Locked-Test numbers for the human authors.
- **`TVT_SUBMISSION_CHECKLIST.md`** — Pre-submission section-to-evidence map and prohibited-claims checklist.
- **`references.bib` & `REFERENCES_VERIFIED.md`** — **48 verified primary references** (`46` Crossref-verified publisher DOIs + `2` primary benchmark URLs) built via `src/build_verified_bib.py`.
- **`tables/tab1_locked_main.tex` .. `tables/tab6_per_block_lobo.tex`** — Auto-generated LaTeX tables verified against `results/locked_eval_v1/combined_val_calib_test.csv` and `results/final_audit/`.
- **`figures/fig1_method_ladder.{pdf,png}` .. `figures/fig6_s38_diagnostics.{pdf,png}`** — Auto-generated publication figures from locked evaluation CSVs.

## 2. Historical / Superseded Story B Working Files (DO NOT SUBMIT)
- **`manuscript.tex` & `manuscript.pdf`** — **HISTORICAL / SUPERSEDED** AI-drafted working reference and compiled PDF from the earlier `Stage 299` RGB-vs-GPS `val`-only development study (`-1.39 pp` pooled-minus-transfer contrast). Preserved strictly for scientific provenance and `paper/rebuild_evidence.py` historical checks. **`manuscript.pdf` is NOT a compiled build of `author_template.tex`.**
- **`PRE_SUBMISSION_REVIEW.md`, `pooled_transfer_rgb_gain.pdf`, `transfer_beam_outcomes.png`** — Historical Story B artifacts.

See [`../../FINAL_SOURCE_OF_TRUTH.md`](../../FINAL_SOURCE_OF_TRUTH.md) and [`../../FINAL_MANUSCRIPT_READINESS_REPORT.md`](../../FINAL_MANUSCRIPT_READINESS_REPORT.md) at the repository root for complete details.
