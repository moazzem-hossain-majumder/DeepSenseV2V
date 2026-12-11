> **[HISTORICAL / SUPERSEDED — STORY B PRELIMINARY MODALITY STUDY]**  
> This note reconciled the retired `Stage 299` development-only working draft (`paper/V2V_BEAM_FORECASTING_MANUSCRIPT.md`). It is **superseded** by [`FINAL_SOURCE_OF_TRUTH.md`](FINAL_SOURCE_OF_TRUTH.md) and [`FINAL_CLAIM_CONSISTENCY_REPORT.md`](FINAL_CLAIM_CONSISTENCY_REPORT.md), which govern the confirmatory **Story A (`f14_power_aware_f11`)** IEEE TVT submission (`paper/TVT/author_template.tex`). Original record preserved below.

# Manuscript source reconciliation

The [development Markdown](paper/V2V_BEAM_FORECASTING_MANUSCRIPT.md) is the canonical scientific working reference. It already distinguished the primary pooled-minus-transfer question from the post hoc ranking result and linked the underlying paired evidence. The [TVT TeX](paper/TVT/manuscript.tex) is a typeset reference with numbered citations. The [former final manuscript](MANUSCRIPT/FINAL_IEEE_MANUSCRIPT.md) now points directly to the canonical source. Its entire old abstract, argument, tables and conclusion were retired together. Git revision 4ffcc60 preserves the prior text.

| Location in retired draft | Correction applied in active sources |
|---|---|
| Abstract and contributions | Primary contrast inconclusive. Exact-hit point increase uncertain. Alternative-only loss identified post hoc on development data. |
| Data and statistical inference | Distinguish 11 observed blocks from 16,643 windows. Report the four stratum sizes, three seeds, equal scenario weights and checkpoint-conditional intervals. Remove the window-based z test and effective sample size guess. |
| Results and captions | Report the denominator for useful alternatives. Attribute the 84.7% share exclusively to the separate K20 model and its greater-than-10-dB misses. Include the S39 reversal and the exploratory spread-rank GPS control. |
| Physical discussion and throughput table | Retire the Gbps ordering and fabricated accounting of one transmission per eligible beam. The returned shortlist has five entries. Link success is evaluated from stored powers. |
| Discussion and conclusion | Loss effects, field performance, and transfer to new routes remain open questions. |
| Review copies | HTML points to the canonical text. ZIPs are historical snapshots. Use the editable human-author template for submission preparation. |

For future edits, update the canonical evidence description first, synchronize TeX including captions, regenerate its PDF, and check against the [claim matrix](PUBLICATION_CLAIM_MATRIX.md). The template is a layout aid with author-supplied content.
