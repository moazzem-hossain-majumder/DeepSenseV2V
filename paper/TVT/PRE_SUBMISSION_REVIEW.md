> **[HISTORICAL / SUPERSEDED — STORY B PRELIMINARY MODALITY STUDY]**  
> This 11 November 2026 review covered the retired `Stage 299` `val`-only RGB-vs-GPS study (`manuscript.tex`). For the active confirmatory **Story A (`f14_power_aware_f11`)** IEEE TVT package (`author_template.tex`), see [`README.md`](README.md), [`TVT_SUBMISSION_CHECKLIST.md`](TVT_SUBMISSION_CHECKLIST.md), and [`../../FINAL_MANUSCRIPT_READINESS_REPORT.md`](../../FINAL_MANUSCRIPT_READINESS_REPORT.md). Historical text preserved below.

# TVT pre-submission review | 11 November 2026

**Disposition.** The numerical result supports a narrowly stated empirical contribution. The current AI-drafted manuscript is a working reference. TVT rule 9 permits AI modification of author-generated text and prohibits AI tools from generating article content in place of an author. Adding names, approving this draft or appending a disclosure does not resolve that issue. For this venue, the human authors need to develop their own account from the data, protocols and analysis. The editable author template provides the layout for that work. Human authors should also review the role of AI-generated experimental code and figures and describe actual use accurately. [TVT instructions, especially items 6 and 9](https://vtsociety.org/publication/ieee-transactions-vehicular-technology/guidelines-authors/instructions) · [IEEE disclosure policy](https://open.ieee.org/author-guidelines-for-artificial-intelligence-ai-generated-text/)

## Claim supported by the experiments

For this full-codebook adaptation, on the four explored DeepSense-V2V scenarios, adding RGB changed the share of all excluded-scenario windows that succeeded through an alternative beam by −25.28 percentage points (paired block interval −30.64 to −15.86). The exact-hit point estimate increased by 5.42 points with an interval spanning zero. The separately measured 84.7% candidate-exclusion share pertains to severe misses of the 20-candidate geometry-constrained architecture. The original pooled-minus-transfer contrast for the full-codebook model was inconclusive. The alternative-beam decomposition was post hoc. Four explored scenarios and few recording blocks constrain inference.

## Closest prior art

- Fabiani et al. already forecast V2V beams from GPS and front/rear cameras using shifted-window fusion, and report both exact-beam accuracy and power loss. Architecture, sensor combination and use of both endpoints are established. [Published paper](https://doi.org/10.1109/IEEEConf60004.2024.10942842)
- Mollah et al. already compared fused and unimodal models on the same four scenarios, using a 64-beam task and random 6:2:2 partitions within each scenario. The present study's paired leave-one-scenario-out design and decomposition of near-optimal alternatives provide a narrower point of distinction. [Published paper](https://doi.org/10.1109/GLOBECOM59602.2025.11432270) · [Experimental setup, section IV](https://arxiv.org/html/2509.11112v1)
- BeamBench evaluated multimodal predictions under distribution shift. Wang et al. examined cross-environment label-space shift and proposed few-shot adaptation using measured power for pairwise ranking. These studies rule out a broad novelty claim about cross-environment evaluation or power-informed ranking. [BeamBench author manuscript](https://alloulah.github.io/docs/Arnold22_BeamBench.pdf) · [Wang et al., PIMRC 2026](https://doi.org/10.1109/PIMRC69400.2026.11711825)
- The challenge already scored power loss. Its citation guidance requests the dataset papers and the corresponding position and vision studies. The TVT copy includes them. [Challenge and citation guidance](https://deepsense6g.net/beam_prediction_challenge_2023)

**Search scope.** Compared title and concept searches for DeepSense V2V beam forecasting, GPS and RGB ablation, power loss, alternative beams, candidate exclusion and cross-environment generalization. Checked primary texts, publisher or institutional records and DOI metadata. The inspected sources did not establish a prior report of this specific paired finding. This targeted review cannot establish global priority. No first-ever claim is warranted.

## Citation and production decisions

The TVT reference copy has numbered references in citation order. Published records replace preprints for the dataset, Fabiani and Mollah. BeamBench is identified as an author-hosted manuscript because a publisher record was not verified for that title. The venue copy uses the IEEEtran journal class, 10-point body text, full-width title, two columns, abstract, index terms and figure captions. Treat it as a regular-paper reference layout; initial regular submissions may occupy at most 14 pages including references and biographies. The older Markdown/HTML review package predates this venue audit.

## Byline and affiliations

Pending direct confirmation of the author-approved order, exact department/institution/city/country for each author, corresponding email and approval by every listed author. Repository ownership and the workstation account do not verify contributions, affiliations or consent.
