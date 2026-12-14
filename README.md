# DeepSenseV2V | Coverage and power loss with five probes

**Post-review finding.** The [heading and RF initialization audit](results/heading_audit_v7/README.md) supersedes the interpretation of the slow-motion result below. Changing the heading estimator reduced development pool exclusions from 1,652 to 136. The linked discussion manuscript predates this check.

**[Read the current manuscript](paper/deliverables/current/DeepSense-V2V.pdf)** Â· [LaTeX source](paper/deliverables/current/DeepSense-V2V.tex) Â· [Overleaf ZIP](paper/deliverables/current/DeepSense-V2V-source.zip) Â· [Supplement](paper/deliverables/current/supplement.pdf) Â· [Supplement source](paper/deliverables/current/Supplement-source.zip)

This AI-generated discussion package is for research feedback. The [TVT template](paper/TVT/README.md) is a separate human-authoring aid. Earlier drafts are [archived](paper/deliverables/archive). No article has been submitted through this workflow.

## Current review package

[Protocol](paper/MECHANISM_V6.md) · [Evidence and limitations](results/mechanism_v6/README.md) · [All 48 policies](results/mechanism_v6/val_summary.csv) · [Block influence](results/mechanism_v6/influence.csv) · [Paired intervals](results/mechanism_v6/val_intervals.csv)

**Where does exchange help?** In 3,385 of 14,240 delayed development histories, GPS estimates placed the receiver below 3 m/s and the other vehicle within 20 m. This group contained 1,573 of 1,652 geometric exclusions. Exchange 64 gained 20.83 coverage points there and lost 0.10 elsewhere under window weighting. The [overlap](results/mechanism_v6/val_overlap.csv) and [threshold checks](results/mechanism_v6/val_grid.csv) were retrospective. Four of eight blocks containing these histories improved. Scenario 39 Block 8 alone contributed 670 exclusions.

All four RF filename clocks in Scenario 36 precede CSV timestamps by 655 ms across 24,799 rows. The nominal five-row cutoff can fall after the logged sweep. Physical acquisition time remains unresolved. We moved GPS histories 19 rows earlier in training and evaluation, giving about 2.4 seconds of CSV separation. [Clock evidence](results/selection_v5/margins.csv) · [Unsent maintainer inquiry](paper/SCENARIO36_INQUIRY.md)

| Delayed development comparison, equal scenario weights | Within 3 dB | Mean deficit | Above 10 dB |
|---|---:|---:|---:|
| GPS 64 | 80.20% | 5.025 dB | 15.73% |
| **Exchange 64, training choice** | **86.29%** | **2.332 dB** | **6.94%** |
| Trajectory with 2.4 s extrapolation | 77.66% | 5.650 dB | 18.59% |
| Exchange refit with 2.4 s extrapolation | 84.30% | 2.740 dB | 8.87% |
| Full-feature power forest | 82.54% | 1.936 dB | 5.17% |
| Selective, 0.25 dB | 85.97% | 1.875 dB | 5.43% |
| Selective, 1 dB | 87.49% | 1.902 dB | 5.30% |

The [training choice](results/mechanism_v6/choice.json) maximizes coverage percentage minus twice mean deficit in dB. The 1 dB gate led development with a paired score advantage of 2.06 points over Exchange 64, interval −0.25 to 3.47. The original 64-beam hindsight ceiling was 86.66% on these windows. No new calibration or test scoring, independent drives or field latency measurements are claimed.

## Reproduction and prior evidence

Run the following from the root with requirements-ci.txt installed. The full suite also requires PyTorch and the remaining research dependencies.

```sh
python paper/internal_review/selection.py
python paper/internal_review/mechanism.py
python -m pytest -q -m public_evidence tests/test_mechanism_v6.py tests/test_selection_v5.py tests/test_internal_evidence.py tests/test_posthoc_v3.py tests/test_joint_v4.py
```

- [Build the paper](paper/internal_review/README.md) · [Inference and benchmark code](src/serve_v5.py) · [Initial study](results/selection_v5/README.md) · [Extension reconstruction](src/rebuild_v6.py)
- [Original five-row comparison](results/locked_eval_v1/test_summary.csv) · [Retrospective controls](results/review_v3/README.md) · [Earlier development experiments](results/review_v2/README.md)
- [Local search](results/joint_v4/README.md) · [Synthetic sensitivity](results/dhaka_v2/README.md) · [Historical project notes](docs/historical/README.md)
