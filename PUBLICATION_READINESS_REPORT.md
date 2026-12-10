# IEEE TVT readiness after manuscript development

**Major Revision. Research quality 6/10. Submission readiness 4/10.** These are judgments about this manuscript and evidence, not acceptance probabilities. The previous assessment also recommended Major Revision. The revision makes the comparison inspectable and materially improves the working paper. It adds no independent routes, interventions or radio measurements.

## Decision for the current submission

Proceed to human manuscript preparation as a retrospective study of Scenarios 36–39. The contribution is the measured change in five-beam shortlist composition for the selected checkpoints. Exclusion of a scenario applies within a model fit. The four scenarios were all explored during project development. Independent-route performance remains untested. New data collection and additional model fitting are outside this submission plan. The reviewer assessments below describe the evidence limits and the earlier working draft.

## Completed improvements

The four-page IEEE reference now presents the design, a mathematical partition of successes, the primary full-codebook contrast, all four scenario effects, conditional uncertainty and a deletion-sensitivity table. The K20 diagnostic has its own model, threshold and denominator. The discussion separates offline power from scheduled probing and packet delivery. A new script rebuilds the primary figure from development aggregates. Tectonic compiled the PDF and all four rendered pages were inspected. The former three-page PDF was a short working draft. The new PDF has a complete scientific argument and remains an AI-drafted working reference.

## Three separate reviewer assessments

| Reviewer | Score and recommendation | Major concern | Minor concern | Required revision and response |
|---|---|---|---|---|
| Wireless communications | 6/10, Major Revision | A five-beam power opportunity assumes the strongest candidate can be identified before the link changes. Spatial calibration and timed trials are absent. | Distinct beam indices need not represent distinct physical paths. | Changed path wording, made ideal selection explicit and cited directional coherence literature. Freeze the geometry comparator for new drives. Instrument the link before claiming real latency or throughput. |
| Machine learning | 6/10, Major Revision | Fixed encoder, spatial pooling, uncertain RGB timing and the S39 reversal prevent a general camera or loss-function interpretation. | Zero visual contribution could be mistaken for an inference-time ablation. | Clarified separately trained matched arms and specified rank indices. Preserve the S39 exception. Use a controlled objective intervention before attributing the behavior to the training loss. |
| Statistical methodology | 6/10, Major Revision | Few blocks per stratum, pooled selection reuse and discovery of the alternative endpoint after the comparison limit inference. | All-window percentages can be mistaken for one pooled frequency. | Clarified scenario weighting, opposing interaction estimates and uncertainty in both directions. Independent drives remain necessary for confirmation. |

These are three independent AI reviewer passes, not external editorial or peer-review decisions.

## Five remaining weaknesses

1. Four repeatedly explored scenarios and only 11 observed blocks provide little independent recording diversity. External confirmation requires new drives.
2. The primary interaction is imprecise and mixes scenario exclusion with the pooled arm’s reuse of checkpoint-selection windows. It cannot establish equivalence.
3. The most informative result was discovered post hoc. Replication must fix this endpoint and the geometry baseline in advance.
4. Architecture adaptation, objective and uncertain camera timing cannot be disentangled with the saved predictions. A loss intervention requires matched fits and isolated training data. Physical timing needs acquisition metadata.
5. The offline best-of-five scoring assumption has no measured latency, feedback, packet-delivery or throughput counterpart. Deployment claims require instrumented link trials.

## Human manuscript and submission work

The authors must compose the submission in their own words, check interpretation and sources against the original works, confirm byline, affiliations, contributions, funding and disclosures, then verify the final layout. TVT Rule 9 permits editing author-generated text with acknowledgment and prohibits AI generating article content in place of an author. The AI working draft cannot be converted into a compliant human submission merely by adding a byline. For a narrowly descriptive submission, hardware testing and a new training run are unnecessary if the corresponding claims stay outside scope. [TVT instructions](https://vtsociety.org/publication/ieee-transactions-vehicular-technology/guidelines-authors/instructions) · [Author template](paper/TVT/author_template.tex) · [Prospective experiments](EXPERIMENTAL_ROADMAP.md)

## Reviewer follow-up, 9 December 2026

**Major Revision remains appropriate.** The [paired comparison](PUBLICATION_CLAIM_MATRIX.md) strengthens the diagnosis. S39 shows learned GPS outperforming both geometry and the camera arm. The strongest observed GPS rank-spread result also trades lower exact accuracy for better power success. The contribution is empirical accounting under matched five-beam budgets. Existing work already covers fusion, power metrics and scenario shift. [Literature comparison](NOVELTY_AND_RELATED_WORK_AUDIT.md)

For the current scope, prioritize human interpretation of the S39 GPS control and the post hoc ranking comparisons, then author verification and disclosures. The next scientific priority is a matched loss intervention using isolated training data. No independent drives are available. Physical steering calibration, synchronized per-window position uncertainty, camera quality and radio measurements remain unresolved. The [CPU forward-pass measurement](PHYSICAL_LAYER_VALIDATION.md) covers only a portion of the pipeline. External replication and hardware experiments remain optional extensions for broader claims.
