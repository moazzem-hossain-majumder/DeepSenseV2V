# Final scientific consistency audit · 8 December 2026

**Major Revision.** The primary question was whether the incremental camera effect on within-3-dB success changed from pooled to excluded-scenario training. Its interval spans zero. The strongest descriptive result concerns a different question. Among all excluded-scenario validation windows, a useful alternative beam supplied 44.95% success with GPS and 19.67% with GPS plus RGB. This secondary decomposition was identified post hoc.

## Evidence rerun

From the repository root using Python 3.11, the following completed successfully:

    python results/swin_comparison_v1/stage299/reproduce.py
    python results/statistical_audit/robustness.py
    python -m src.audit_model_validation
    python -m src.candidate_physics_audit

The first two recovered all 20 stored full-codebook contrasts and their paired intervals. The prediction-level check independently computed the absolute exact, power and alternative rates from saved validation scores and profiles. The candidate audit checked nested sets, nonnegative loss components and the threshold partition on individual windows. The recalculated statistical audit outputs produced no tracked changes. Block totals were also summed separately by scenario for a single contrast to avoid counting model seeds or contrasts multiple times. The [claim matrix](PUBLICATION_CLAIM_MATRIX.md) gives counts, differences, intervals, omission ranges and explicit denominators.

These are analyses of saved development outputs. Model optimization, sensor synchronization, raw partition construction and independent acquisition were not reproduced. Calibration, reserved test data and mixed raw caches were outside the audit. [Reproduction scope](REPRODUCIBILITY_REPORT.md)

## Change log

- Selected the existing development Markdown as the authoritative AI-drafted scientific reference. Retired the conflicting “FINAL” article and HTML duplicate. Updated the corresponding TeX and rendered its three-page PDF.
- Added observed block counts, the inconclusive primary contrast in the abstract, the S39 exception, and the exploratory spread-rank GPS control. Corrected the attribution of historical split checks. Preserved valid paired and width-specific evidence.
- Removed an invalid confirmatory test, an invented effective-unit interpretation, a causal account of cross-entropy and a throughput leaderboard from the active article path.
- Updated README, historical notices, supplementary table labels and the historical figure directory. Frozen numerical records, archive snapshots and model checkpoints retain their provenance.
- Rechecked the narrow novelty argument against GPS-camera tracking, multimodal transformer comparisons and reported scenario dependence. The finite contribution is the paired decomposition on identical windows and separate candidate-set accounting. The mathematical partition follows from set inclusion. Prior work already establishes each broader research area. [Fabiani et al.](https://cmsworkshops.com/Asilomar2024/view_paper.php?PaperNum=1128) · [Mollah et al.](https://arxiv.org/html/2509.11112v1) · [Stage-wise and LLM fusion comparison](https://ieeexplore.ieee.org/abstract/document/11711703)
- Verified current TVT author instructions. Human composition, confirmed byline and disclosures remain submission requirements. [Official instructions](https://vtsociety.org/publication/ieee-transactions-vehicular-technology/guidelines-authors/instructions)

## Review files

[Publication claim matrix](PUBLICATION_CLAIM_MATRIX.md) · [Manuscript reconciliation](MANUSCRIPT_CONSISTENCY_REPORT.md) · [Author revision guide](FINAL_AUTHOR_REVISION_GUIDE.md) · [Physical-layer checklist](PHYSICAL_LAYER_CLAIM_CHECKLIST.md) · [Historical and stale claims](REPOSITORY_STALE_CLAIM_REPORT.md) · [Final readiness review](FINAL_IEEE_READINESS_REVIEW.md)
