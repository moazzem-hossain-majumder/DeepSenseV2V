> **[HISTORICAL / SUPERSEDED — STORY B PRELIMINARY MODALITY STUDY]**  
> This note evaluated the earlier `Stage 299` development-only (`val`) RGB-vs-GPS study (`-1.39 pp` primary contrast). It is **superseded** by [`FINAL_SOURCE_OF_TRUTH.md`](FINAL_SOURCE_OF_TRUTH.md), [`FINAL_MANUSCRIPT_READINESS_REPORT.md`](FINAL_MANUSCRIPT_READINESS_REPORT.md), and [`UPDATED_IEEE_TVT_ACTION_CHECKLIST.md`](UPDATED_IEEE_TVT_ACTION_CHECKLIST.md) for the confirmatory **Story A (`f14_power_aware_f11`)** IEEE TVT paper. Original record preserved below.

# Author evidence package · Major Revision

Research evidence 6/10. TVT readiness 4/10. These qualitative judgments reflect the unresolved primary contrast, limited recording diversity and human authorship requirement. The new controls strengthen the empirical explanation without adding independent replication.

## Working title options

- Five-Beam Selection Across Four DeepSense-V2V Scenarios
- Candidate Coverage and Useful Alternatives in GPS-Ranked V2V Beam Forecasts

**Research question.** At a fixed budget of five, how often does an eligible near-maximum beam survive selection, and how do the measured outcomes change with sensor inputs and rank spacing?

- **Primary.** Preserve the original pooled-minus-transfer comparison, −1.39 pp [−13.01,+8.49]. Selection reuse limits its interpretation. A null-crossing interval leaves the direction unresolved.
- **Secondary.** Report exact hit +5.42 pp [−2.86,+9.98], best-of-five loss +5.31 dB and first-ranked loss −4.08 dB for transfer RGB minus GPS.
- **Post hoc.** Alternative-only −25.28 pp. Explain that every window contributes to the denominator. Include the [matched arm table](results/paired_geometry/summary.csv), especially the S39 learned GPS result.
- **Exploratory.** Pair the [width figure](results/rank_sensitivity/width.png) with the [block table](results/rank_sensitivity/blocks.csv) and explain the single adverse block. Separate the K20 learned oracle from the deterministic spread case. Use the [main interval figure](paper/full_codebook_contrasts.png) to show the original primary analysis.
- **Unverified.** Omit causal loss attribution, camera superiority, independently generalizable width selection, new-route guarantees, first-ever discovery, packet delivery and real-time throughput claims. The training-only probe belongs in technical supporting material if used.

## Submission checklist

1. Write the article from the evidence in the [author template](paper/TVT/author_template.tex). Check the [literature comparison](NOVELTY_GAP_ANALYSIS.md) and [method corrections](FINAL_INDEPENDENT_RESEARCH_AUDIT.md). Keep the AI working reference separate.
2. Confirm contributions, byline order, affiliations, corresponding contact, funding, permissions and related submissions. Verify citations and approve all numerical interpretations.
3. Under TVT Rule 9, authors must generate article content themselves and acknowledge AI editing of author-generated text. Verify the actual use of code, figures and AI assistance. Check Rule 6 formatting, including the initial regular-paper limit of 14 pages, single-column title, two-column body and minimum 10-point type. [TVT instructions](https://vtsociety.org/publication/ieee-transactions-vehicular-technology/guidelines-authors/instructions)
4. Keep the current scope retrospective. For stronger claims, obtain a verified isolated development export before the matched loss comparison and new acquisitions before any independent replication claim. [Research roadmap](EXPERIMENTAL_ROADMAP.md)
