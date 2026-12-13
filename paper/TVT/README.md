# Human-authoring template and historical material

**[Current discussion manuscript](../deliverables/current/DeepSense-V2V.pdf)** · [Current source](../deliverables/current/DeepSense-V2V.tex) · [Reviewer response](../../results/review_v3/README.md)

The files in this folder serve as authoring aids or records of earlier work. The template contains placeholders by design. Use the current discussion package for research review. Consult the timing audit before reusing any older claims about causal GPS inputs or deployment.

## Human-authoring resources

- **`author_template.tex`** is a blank writing template. Results VI-A retains F14 as primary. VI-B includes [Table VII](tables/tab7_exploratory_power.tex) for exploratory development results only. Run `python -m src.render_power_extension` from the repository root to regenerate it. The template has been previewed with Tectonic. Remove the preview-only `\nocite` command when human authors insert citations. The historical PDF below belongs to a different study.
- VI-C uses [Table VIII](tables/tab8_published_controls.tex). Run `python -m src.render_published_controls` from the repository root. See the [development comparison](../../results/published_controls_v1/README.md).
- VI-D uses [Table IX](tables/tab9_robust_swap.tex) for the exploratory guarded extension and threshold-only ablation. Regenerate with `python -m src.render_robust_swap`.
- The appendix uses [Table X](tables/tab10_dhaka.tex) for synthetic sensitivity only. Verify with `python -m src.dhaka_replay` and regenerate with `python -m src.dhaka_table`. [Dhaka v2 protocol and results](../../results/dhaka_v2/README.md).
- **`AUTHOR_EVIDENCE_BRIEF.md`** — Verified factual brief, physical-layer math, Propositions 1–3, and exact Val / Held-Out Calib / Locked-Test numbers for the human authors.
- **`TVT_SUBMISSION_CHECKLIST.md`** — Pre-submission section-to-evidence map and prohibited-claims checklist.
- **`references.bib` & `REFERENCES_VERIFIED.md`** — **48 verified primary references** (`46` Crossref-verified publisher DOIs + `2` primary benchmark URLs) built via `src/build_verified_bib.py`.
- **`tables/tab1_locked_main.tex` .. `tables/tab6_per_block_lobo.tex`** — Auto-generated LaTeX tables verified against `results/locked_eval_v1/combined_val_calib_test.csv` and `results/final_audit/`.
- **`figures/fig1_method_ladder.{pdf,png}` .. `figures/fig6_s38_diagnostics.{pdf,png}`** — Auto-generated publication figures from locked evaluation CSVs.

## 2. Historical / Superseded Story B Working Files (DO NOT SUBMIT)
- **`manuscript.tex` & `manuscript.pdf`** — **HISTORICAL / SUPERSEDED** AI-drafted working reference and compiled PDF from the earlier `Stage 299` RGB-vs-GPS `val`-only development study (`-1.39 pp` pooled-minus-transfer contrast). Preserved strictly for scientific provenance and `paper/rebuild_evidence.py` historical checks. **`manuscript.pdf` is NOT a compiled build of `author_template.tex`.**
- **`PRE_SUBMISSION_REVIEW.md`, `pooled_transfer_rgb_gain.pdf`, `transfer_beam_outcomes.png`** — Historical Story B artifacts.

See [`../../FINAL_SOURCE_OF_TRUTH.md`](../../FINAL_SOURCE_OF_TRUTH.md) and [`../../FINAL_MANUSCRIPT_READINESS_REPORT.md`](../../FINAL_MANUSCRIPT_READINESS_REPORT.md) at the repository root for complete details.
