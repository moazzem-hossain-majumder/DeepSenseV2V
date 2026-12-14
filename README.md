# DeepSenseV2V | Heading ambiguity and feedback cost

**[Read the current manuscript](paper/deliverables/current/DeepSense-V2V.pdf)** Â· [LaTeX source](paper/deliverables/current/DeepSense-V2V.tex) Â· [Overleaf ZIP](paper/deliverables/current/DeepSense-V2V-source.zip) Â· [Supplement](paper/deliverables/current/supplement.pdf) Â· [Supplement source](paper/deliverables/current/Supplement-source.zip)

This AI-generated discussion package is for research feedback. The [TVT template](paper/TVT/README.md) is a separate human-authoring aid. Earlier drafts are [archived](paper/deliverables/archive). No article has been submitted through this workflow.

## Current review

[Peer-review ZIP](paper/deliverables/current/Peer-review.zip) · [Study protocol](paper/FEEDBACK_V8.md) · [Evidence and replay](results/feedback_v8/README.md) · [All results](results/feedback_v8/test_summary.csv) · [Paired ranges](results/feedback_v8/paired.csv)

The [heading audit](results/heading_audit_v7/README.md) motivated a change in the geometric ordering. The training-selected GPS menu holds heading below 3 m/s when a prior displacement of at least 3 m is available. We froze the choice in 33055d4 before re-evaluating 16,796 targets on 13 previously examined blocks. The new comparison has no independently collected drives.

| Policy | Within 3 dB | Mean deficit |
|---|---:|---:|
| Original trajectory menu | 76.57% | 4.789 dB |
| Exchange 64 | 80.89% | 3.329 dB |
| **Conditional GPS menu** | **89.35%** | **1.958 dB** |
| Fixed hybrid, 24-row feedback | 83.57% | 2.097 dB |
| Fixed hybrid, one-row feedback | 92.36% | 0.920 dB |

All GPS inputs have at least 24 rows of separation. The conditional menu makes the same decisions as the original at and above 3 m/s. Most of its gain comes below 0.5 m/s. Faster feedback changes the comparison. The SNR analysis is conditional. A separate [SSP-Raymobtime check](results/feedback_v8/external.csv) evaluates candidate restriction only. No real-time or independent drive replication is claimed.

## Reproduction and prior evidence

Run the following from the root with requirements-ci.txt installed. The full suite also requires PyTorch and the remaining research dependencies.

```sh
python paper/internal_review/feedback.py
python paper/internal_review/selection.py
python paper/internal_review/mechanism.py
python -m pytest -q -m public_evidence tests/test_feedback_v8.py tests/test_mechanism_v6.py tests/test_selection_v5.py tests/test_internal_evidence.py tests/test_posthoc_v3.py tests/test_joint_v4.py
```

- [Build the paper](paper/internal_review/README.md) · [Inference and benchmark code](src/serve_v5.py) · [Initial study](results/selection_v5/README.md) · [Extension reconstruction](src/rebuild_v6.py)
- [Original five-row comparison](results/locked_eval_v1/test_summary.csv) · [Retrospective controls](results/review_v3/README.md) · [Earlier development experiments](results/review_v2/README.md)
- [Local search](results/joint_v4/README.md) · [Synthetic sensitivity](results/dhaka_v2/README.md) · [Historical project notes](docs/historical/README.md)
