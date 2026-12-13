# DeepSenseV2V | Five-probe beam selection on recorded V2V sweeps

**[Read the current manuscript](paper/deliverables/current/DeepSense-V2V.pdf)** · [LaTeX source](paper/deliverables/current/DeepSense-V2V.tex) · [Overleaf ZIP](paper/deliverables/current/DeepSense-V2V-source.zip) · [Synthetic supplement](paper/deliverables/current/supplement.pdf) · [Supplement source](paper/deliverables/current/Supplement-source.zip)

This AI-generated discussion package is for research feedback. The [TVT template](paper/TVT/README.md) is a separate human-authoring aid. Earlier drafts are [archived](paper/deliverables/archive). No article has been submitted through this workflow.

## Findings and limits

**[Joint replacement and input-age study](results/joint_v4/README.md)** · [Frontiers](results/joint_v4/frontier.csv) · [Paired results](results/joint_v4/contrasts.csv). On 14,240 matched development windows, searching up to two additional swaps from frozen F14 reduced mean deficit by 0.454 dB. Coverage fell by 0.419 points despite a local no-extra-misses constraint. The coverage interval spans zero. These additional policies have no new test results.

Power-aware exchange (PAE, model F14) is the primary method. It can replace one or two of the five directions proposed by a GPS trajectory policy. The receiver scores candidates before spending its five probes. We count both recoveries of excluded directions and useful beams lost through replacement.

| Same 19,631 windows across 13 blocks | Within 3 dB | Mean loss | Evidence |
|---|---:|---:|---|
| Trajectory GPS | 79.64% | 4.457 dB | Original evaluation |
| Fixed replacement | 80.35% | 3.898 dB | Original evaluation |
| Power-aware exchange | 84.11% | 2.884 dB | Original evaluation |
| Forest selecting for power | 81.56% | 2.434 dB | Post hoc |

These are equal-scenario averages over recorded DeepSense-V2V Scenarios 36–39. The forest trades lower loss for lower coverage. The 64-candidate pool is a design choice. Its retrospective coverage ceiling was 83.84%, with a paired interval for exchange minus ceiling of −2.46 to +1.87 points. Widening it to 128 removed 1,040 of 3,193 exclusions.

**Timing limitation.** At least one GPS filename timestamp fell after the nominal cutoff in 13,757 test histories. The mapping to original interpolation endpoints is unavailable. The five-row forecast is an offline benchmark. Strict 500 ms availability, performance on new drives and on-vehicle latency remain unverified.

## Evidence and reproduction

- [Review findings and remaining issues](results/review_v3/README.md) · [Design](paper/POSTHOC_V3.md) · [GPS audit](results/review_v3/timing_audit.csv)
- [Original frozen evaluation](results/locked_eval_v1/test_summary.csv) · [Post hoc comparisons and ablations](results/review_v3/results.csv) · [Compiled timings](results/review_v3/compiled.csv)
- [Development controls](results/review_v2/README.md) · [Guarded extension](results/robust_swap_v1/README.md) · [Dhaka synthetic sensitivity](results/dhaka_v2/README.md)
- [Manuscript build](paper/internal_review/README.md) · [Authoring and historical documents](FINAL_SOURCE_OF_TRUTH.md)

Run the public checks with Python and the dependencies in requirements-ci.txt.

```sh
python paper/internal_review/audit.py
python -m pytest -q -m public_evidence tests/test_internal_evidence.py tests/test_posthoc_v3.py
```

The earlier detailed methods and historical results remain in [the prior repository guide](https://github.com/moazzem-hossain-majumder/DeepSenseV2V/blob/6165f6e/README.md). Its timing and deployment language predates the GPS audit.

## Installation

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -r requirements-ci.txt
```

---

## Reproduction Commands & Three-Tier Scope ([`FINAL_REPRODUCIBILITY_SCOPE.md`](FINAL_REPRODUCIBILITY_SCOPE.md))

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

## Repository Structure & Canonical Source-of-Truth Hierarchy

| Role | Path | Description |
|---|---|---|
| **Root Source of Truth** | [`FINAL_SOURCE_OF_TRUTH.md`](FINAL_SOURCE_OF_TRUTH.md) | Resolves Story A (primary TVT paper) vs Story B (retired dev study). |
| **Claim & Readiness Audits** | [`FINAL_CLAIM_CONSISTENCY_REPORT.md`](FINAL_CLAIM_CONSISTENCY_REPORT.md), [`FINAL_MANUSCRIPT_READINESS_REPORT.md`](FINAL_MANUSCRIPT_READINESS_REPORT.md), [`FINAL_REPRODUCIBILITY_SCOPE.md`](FINAL_REPRODUCIBILITY_SCOPE.md), [`UPDATED_IEEE_TVT_ACTION_CHECKLIST.md`](UPDATED_IEEE_TVT_ACTION_CHECKLIST.md) | Complete claim reconciliation, Section I–VIII blueprint, mandatory equations, Tier A/B/C scope, and author checklist. |
| **Confirmatory Results** | [`results/locked_eval_v1/combined_val_calib_test.csv`](results/locked_eval_v1/combined_val_calib_test.csv), [`results/final_audit/STATISTICAL_AUDIT_REPORT.md`](results/final_audit/STATISTICAL_AUDIT_REPORT.md) | Frozen `Val`/`Calib`/`Test` outputs, 13-block 3-seed table, 13-fold LOBO, 5-way CI sensitivity. |
| **Technical Audits** | [`AUDIT/PRIOR_ART_AND_NOVELTY_MATRIX.md`](AUDIT/PRIOR_ART_AND_NOVELTY_MATRIX.md), [`AUDIT/F14_POWER_AWARE_VALIDATION.md`](AUDIT/F14_POWER_AWARE_VALIDATION.md), [`AUDIT/PHYSICAL_LAYER_DEPLOYMENT_AUDIT.md`](AUDIT/PHYSICAL_LAYER_DEPLOYMENT_AUDIT.md), [`AUDIT/FINAL_REPOSITORY_AUDIT.md`](AUDIT/FINAL_REPOSITORY_AUDIT.md) | 48-paper comparison matrix, Propositions 1–3 proofs, PHY/latency audit, forensic repo audit. |
| **IEEE TVT Package** | [`paper/TVT/README.md`](paper/TVT/README.md), [`paper/TVT/author_template.tex`](paper/TVT/author_template.tex), [`paper/TVT/AUTHOR_EVIDENCE_BRIEF.md`](paper/TVT/AUTHOR_EVIDENCE_BRIEF.md), [`paper/TVT/references.bib`](paper/TVT/references.bib) | Human-authoring template, `tab1..6`, `fig1..6`, and **48 Crossref-verified references**. |
| **Historical / Superseded** | `paper/V2V_BEAM_FORECASTING_MANUSCRIPT.md`, `paper/TVT/manuscript.{tex,pdf}`, `IEEE_TVT_FINAL_READINESS.md`, `PUBLICATION_CLAIM_MATRIX.md` | Banner-labeled historical Story B (`Stage 299` `val`-only) records; **do not submit**. |

---

## Citation Information

Please cite the primary DeepSense 6G V2V dataset publications ([`paper/TVT/references.bib`](paper/TVT/references.bib)):
- A. Alkhateeb *et al.*, "DeepSense 6G: A Large-Scale Real-World Multi-Modal Sensing and Communication Dataset," *IEEE Communications Magazine*, 2023, DOI: `10.1109/MCOM.006.2200730`.
- J. Morais *et al.*, "Position-Aided Beam Prediction in the Real World: How Useful GPS Locations Actually Are?" (*ICC 2023*) and "DeepSense-V2V: A Vehicle-to-Vehicle Multi-Modal Sensing, Localization, and Communications Dataset," *IEEE Transactions on Vehicular Technology*, 2025, DOI: `10.1109/TVT.2025.3578349`.
