> **[HISTORICAL PROVENANCE — PRE-LOCKED-EVAL DEVELOPMENT AUDIT (`c343722`)]**  
> This audit covered pre-Study-V2 development artifacts (`Stage 299`, `val` split only). For the post-locked-evaluation authoritative registry and forensic audit covering `f14_power_aware_f11`, use [`FINAL_SOURCE_OF_TRUTH.md`](FINAL_SOURCE_OF_TRUTH.md), [`FINAL_CLAIM_CONSISTENCY_REPORT.md`](FINAL_CLAIM_CONSISTENCY_REPORT.md), and [`AUDIT/FINAL_REPOSITORY_AUDIT.md`](AUDIT/FINAL_REPOSITORY_AUDIT.md). Original record preserved below.

# Complete forensic audit of the development evidence

**Disposition: major revision.** The reproducible result is an offline diagnostic of paired rankings under scenario exclusion. Geometric diversity of proposals, power-based utility and strong control selection matter. The four-scenario corpus cannot answer whether the result will replicate on another route.

## Scope and provenance

Baseline Git commit c343722. Inspect the tracked path inventory, line-indexed narrative evidence and 30 checkpoint checks in results/statistical_audit. Source review included public entry points, both manuscripts, the TVT working files, historical audit documents, experiment plans, prediction/metric code and the synthetic benchmark. Empirical reanalysis used development-only artifacts, with scripts linked in REPRODUCIBILITY_REPORT.md. Inventory is broader than content verification. The line-level index is discovery evidence, not an endorsement of every historical statement. No blanket claim of independent reproduction of all EDA, historical training runs or raw data collection is made. Restricted partitions and mixed data sources were deliberately excluded. No historical frozen artifacts were modified by these analyses.

## Contradictions and disposition

README equated exclusion of the true maximum with unavoidable loss above 10 dB; the latter requires *every* eligible beam to be more than 10 dB down. It described the K40 versus GPS contrast as a width effect and treated candidate counts as probe counts. It assigned significance and a causal explanation to a post hoc difference. Earlier reports asserted ten independent blocks and zero reads; observed keys number eleven and the historical loader materializes mixed arrays. The older author review mistakenly describes reference copies as submission-ready. The synthetic PAR-Net/KM-ACC numbers were generated from hardcoded inputs and deterministic scoring perturbations. The original files and Git history retain forensic evidence; only the verified development evidence belongs in publication claims.

## Change log and verification

| Files | Correction and scientific concern | Verification | Residual limitation |
|---|---|---|---|
| README.md; historical report notices | Correct dataset unit, claims, significance, probe counts and safe commands | Compared to regenerated tables | Earlier signed-off prose in Git is historical |
| src/forensic_evidence_inventory.py; tracked_inventory.csv; narrative_claim_index.csv; checkpoint_checks.csv; audit_versions.json | Make provenance and exact text locations inspectable | All 30 digest and best-epoch comparisons passed | Full training replay absent |
| results/statistical_audit/robustness.py and per-block, per-seed, per-scenario, omission, interval, sequence and sign-reference outputs and PNG | Address pseudoreplication, multiplicity and influence | Recovered all 20 Stage 299 intervals | Only 2–3 observed blocks per scenario |
| src/audit_model_validation.py; model_validation_diagnostics.csv | Verify comparisons from validation logits and identify panel concentration | Paired arrays checked against geometry and recomputed | No physical panel-angle calibration |
| src/candidate_physics_audit.py; candidate_width and illustrative outputs | Separate candidate exclusion from ranking and model timing assumptions | Per-window identity and threshold partition checked at five widths; 84.7% recovered | GPS rank-spread is exploratory |
| src/exploratory_beam_objectives.py; tests/test_exploratory_beam_objectives.py | Isolate future loss interventions | Five synthetic unit tests passed; fixtures have no performance interpretation | Actual new training requires isolated data and verified neighbor mapping |
| Ten named top-level audit reports | Trace changes to numbers, literature, review and human revision | See MASTER_CLAIM_EVIDENCE_LEDGER and REPRODUCIBILITY_REPORT | Global priority, independent routes and authorship unresolved |
