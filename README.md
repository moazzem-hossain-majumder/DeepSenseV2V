# DeepSenseV2V | Coverage and power loss with five probes

**[Read the current manuscript](paper/deliverables/current/DeepSense-V2V.pdf)** Â· [LaTeX source](paper/deliverables/current/DeepSense-V2V.tex) Â· [Overleaf ZIP](paper/deliverables/current/DeepSense-V2V-source.zip) Â· [Supplement](paper/deliverables/current/supplement.pdf) Â· [Supplement source](paper/deliverables/current/Supplement-source.zip)

This AI-generated discussion package is for research feedback. The [TVT template](paper/TVT/README.md) is a separate human-authoring aid. Earlier drafts are [archived](paper/deliverables/archive). No article has been submitted through this workflow.

## Main comparison

[Study design](paper/SELECTION_V5.md) · [Results and reproducibility](results/selection_v5/README.md) · [All 19 policies](results/selection_v5/val_summary.csv) · [Uncertainty](results/selection_v5/val_intervals.csv)

All four RF filename clocks in Scenario 36 precede CSV timestamps by 655 ms across 24,799 rows. The nominal five-row cutoff can fall after the logged sweep. Physical acquisition time remains unresolved. We moved GPS histories 19 rows earlier in training and evaluation, giving about 2.4 seconds of CSV separation. [Clock evidence](results/selection_v5/margins.csv) · [Unsent maintainer inquiry](paper/SCENARIO36_INQUIRY.md)

| Delayed development comparison | Within 3 dB | Mean deficit | Above 10 dB |
|---|---:|---:|---:|
| GPS 64 | 80.20% | 5.025 dB | 15.73% |
| **Exchange 64, selected on training** | **86.29%** | **2.332 dB** | **6.94%** |
| Exchange 32 | 87.26% | 2.311 dB | 6.81% |
| Exchange 128 | 84.30% | 3.309 dB | 10.23% |
| Full-codebook power forest | 81.16% | 2.109 dB | 5.78% |
| Selective exchange | 86.97% | 1.878 dB | 5.20% |

The [training decision](results/selection_v5/choice.json) used coverage percentage minus twice mean loss in dB. Exchange 64 refits the F14 architecture with common settings. Selective had the best development score. Its paired advantage was 1.59 points with a 95% block interval of −1.58 to 3.18. Scenario 39 drives much of the gain over GPS. The 14,240 development windows come from 11 previously studied blocks. No new test scores, independent drives or field latency measurements are claimed.

## Reproduction and prior evidence

Run the following from the root with requirements-ci.txt installed. The full suite also requires PyTorch and the remaining research dependencies.

```sh
python paper/internal_review/selection.py
python -m pytest -q -m public_evidence tests/test_selection_v5.py tests/test_internal_evidence.py tests/test_posthoc_v3.py tests/test_joint_v4.py
```

- [Build the paper](paper/internal_review/README.md) · [Inference and benchmark code](src/serve_v5.py) · [Training and reconstruction](src/rebuild_v5.py)
- [Original five-row comparison](results/locked_eval_v1/test_summary.csv) · [Retrospective controls](results/review_v3/README.md) · [Earlier development experiments](results/review_v2/README.md)
- [Local search](results/joint_v4/README.md) · [Synthetic sensitivity](results/dhaka_v2/README.md) · [Historical project notes](docs/historical/README.md)
