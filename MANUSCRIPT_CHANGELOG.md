# Manuscript development from a1b23d0

- Reframed the title, abstract and introduction around exact hits, useful substitutes and the five-beam decision. The inconclusive primary interaction appears before the post hoc explanation.
- Added flow of information through pooled and excluded-scenario designs, explicit indicators and a numbered identity in TeX. Clarified separately trained controls, scaling, checkpoint tie handling and repeated-seed averaging. Omitted the exact horizon range from the revised article and retained the documented nominal horizon.
- Replaced the secondary constrained-model figure in the main narrative with full-codebook primary uncertainty and scenario effects. Retained the mutually exclusive outcome figure. The width-specific analysis remains separate in text, including the share attributable to ranking. Historical plots remain available.
- Added the opposite-signed primary scenario contrasts, deletion sensitivities and deterministic GPS rank selection. The caption distinguishes the paired intervals from the scenario point estimates.
- Added physical interpretation of phase coherence, beam alignment and serial scheduling, with ideal beam selection explicit. Added the 2026 stage-wise/LLM fusion comparison and a physical coherence reference. The existing source ledger covers the benchmark, position and vision papers and BeamBench. Bibliographic titles and identities of the IEEE DOI entries were checked using Crossref or DOI content negotiation.
- Updated both working sources and built the four-page IEEE reference. Earlier article snapshots and saved experimental outputs are historical. The [previous assessment](FINAL_IEEE_READINESS_REVIEW.md) records the baseline decision.

## Rebuild from repository root

    python results/swin_comparison_v1/stage299/reproduce.py
    python paper/plot_full_codebook.py
    tectonic paper/TVT/manuscript.tex

The first command reproduced all 20 stored Stage 299 point estimates and conditional intervals in this revision. The plotting script additionally checks the within-scenario identity relating the three endpoints. The [publication claim matrix](PUBLICATION_CLAIM_MATRIX.md) links the supporting artifacts. These checks use saved development outputs. No training or independent route replication was performed.
