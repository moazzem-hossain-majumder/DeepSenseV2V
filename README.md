# DeepSense-V2V development evidence

This project evaluates five-beam forecasts on 16,643 validation windows in four driving scenarios. Eleven recording-block identifiers contribute to the analysis. The 4,000 paired resamples describe conditional uncertainty on these observed recordings.

The full-codebook camera adaptation selected a useful alternative without an exact hit on 19.67% of validation windows under equal scenario weighting, compared with 44.95% for matched GPS. The post hoc difference was −25.28 percentage points. The primary pooled-minus-transfer interaction was inconclusive. For a separate width-20 reranker, all eligible beams were more than 10 dB below the maximum in 84.7% of its severe misses. These offline diagnostics do not measure outage, throughput or causal effects of an objective function.

Start with the [forensic audit](COMPLETE_FORENSIC_AUDIT.md), [claim ledger](MASTER_CLAIM_EVIDENCE_LEDGER.md), [statistical sensitivities](STATISTICAL_ROBUSTNESS_REPORT.md), [validation-only reproduction instructions](REPRODUCIBILITY_REPORT.md), and [author revision guide](MANUSCRIPT_REVISION_GUIDE.md). Historical reports and experiment logs record earlier stages and may contain superseded interpretations. PAR-Net/KM-ACC synthetic diagnostics are excluded. Raw datasets, commercial hardware timing and a locked-test evaluation are outside the validation evidence.

[Dataset and benchmark](https://deepsense6g.net/beam_prediction_challenge_2023) · [Experiment tracker](paper/EXPERIMENT_TRACKER.md) · [Frozen comparison protocol](paper/SWIN_COMPARISON_PROTOCOL.md) · [Canonical scientific manuscript (AI-drafted working reference)](paper/V2V_BEAM_FORECASTING_MANUSCRIPT.md) · [Historical aggregate reproduction package](paper/V2V_BEAM_REVIEW_PACKAGE.zip)

**Current review: Major Revision.** See the [final consistency audit](FINAL_CONSISTENCY_AUDIT.md), [publication claim matrix](PUBLICATION_CLAIM_MATRIX.md), [readiness decision](FINAL_IEEE_READINESS_REVIEW.md) and [human-author instructions](FINAL_AUTHOR_REVISION_GUIDE.md). The exploratory five-rank GPS control reached 83.03% within 3 dB at width 20.

## Current manuscript

Read the [four-page IEEE working PDF](paper/TVT/manuscript.pdf) or the [canonical Markdown](paper/V2V_BEAM_FORECASTING_MANUSCRIPT.md). The [readiness report](PUBLICATION_READINESS_REPORT.md) contains the wireless, machine-learning and statistical reviews. The [experimental roadmap](EXPERIMENTAL_ROADMAP.md) preserves designs for possible follow-up studies. The current paper uses Scenarios 36–39 only. Its next step is human manuscript preparation using the existing evidence. [Revision and build instructions](MANUSCRIPT_CHANGELOG.md)

## Paired geometry comparison

At five outputs, analytic geometry achieved 78.04% within 3 dB. Spreading five GPS ranks over 20 candidates achieved 83.03% on these explored scenarios. The full-codebook camera arm achieved 48.71%. In Scenario 39 it beat geometry (83.04% versus 62.16%), but learned GPS alone reached 90.27%. The camera arm succeeded where both controls missed on 0.30% of Scenario 39 windows, averaged over seeds. These exploratory comparisons use saved validation predictions. [Scenario figure](results/paired_geometry/comparison.png) · [Paired results](results/paired_geometry/summary.csv) · [Reproduction](REPRODUCIBILITY_REPORT.md)


## Candidate selection study

Across four explored scenarios the fraction with an eligible beam within 3 dB rose from 84.75% at width 20 to 86.07% at width 40. Success for the five spread ranks fell from 83.03% to 74.92%. Width 20 beat contiguous geometry in 10 of 11 observed blocks. This post hoc result is conditional on the recorded drives. [Rank sensitivity](FINAL_INDEPENDENT_RESEARCH_AUDIT.md) · [Clean reproduction](REPRODUCIBILITY_STATUS.md) · [Author evidence package](IEEE_TVT_FINAL_READINESS.md)
