# DeepSenseV2V | Five probes with delayed radio feedback

**[Manuscript](paper/deliverables/current/DeepSense-V2V.pdf)** · [Supplement](paper/deliverables/current/supplement.pdf) · [Review guide](paper/deliverables/current/REVIEW.md) · [Complete review ZIP](paper/deliverables/current/Peer-review.zip) · [Main source](paper/deliverables/current/DeepSense-V2V-source.zip) · [Supplement source](paper/deliverables/current/Supplement-source.zip)

This AI-assisted discussion package is for research review. Human authors must verify the evidence, write their account and check the target journal's authorship and disclosure requirements. The [TVT template](paper/TVT/README.md) is separate. The [previous version](paper/deliverables/archive/review-v10) remains available. No submission has been made.

## Which five probes should a receiver use?

We compare coverage within 3 dB of the best beam in a recorded sweep, losses above 10 dB and exact recovery after probing. At one slot of feedback delay the choice depends on the objective.

| Policy | Within 3 dB | Severe misses | Exact winner | Mean deficit |
|---|---:|---:|---:|---:|
| AC-Bayes | 97.36% | 0.42% | 42.70% | 0.442 dB |
| Fixed mix | 95.06% | 1.75% | 80.79% | 0.532 dB |

AC-Bayes is the primary coverage policy. Fixed mix is preferable for the exact winner. The 16,796 road targets come from 13 previously examined blocks in DeepSense scenarios 36–39. Estimates weight scenarios equally. For the 2.30 percentage point coverage difference, adjusted sign-flip and Romano–Wolf p-values are 0.0066 and 0.0795. Evidence of a mean power-deficit improvement is inconclusive. Adaptive probing remains exploratory. Eight of 45 outage targets were met. There are no new independent road drives.

- [Scenario outcomes](results/phase2_v9/test_scenario.csv) · [Paired estimates](results/phase2_v9/paired.csv) · [Leave-one-block-out sensitivity](results/phase2_v9/lobo_sensitivity.csv) · [Pre-probe and post-probe metrics](results/phase2_v9/official_challenge_metrics.csv)
- [Training ablations](results/phase2_v9/ablation_train.csv) · [Clock audit](results/phase2_v9/rgb_timestamp_audit.csv) · [Feasibility audit](results/phase2_v9/crc_feasibility_audit.csv) · [Fixed-budget dominance](results/review_v10/dominance.csv)
- [Panel transitions](results/phase3_v9/panel_handover.csv) · [Reference sensitivity](results/review_v10/floor_sensitivity.csv) · [Streaming replay](results/review_v10/streaming.csv) · [Point forecasts](results/review_v10/persistence.csv)

## What changed with stronger controls?

The [eight-part protocol](paper/REVIEW_V11_PROTOCOL.md) fixed the comparisons before the new runs. [Training choices](results/review_v11/choices.csv) use all four training scenarios. The tuned mix probes three local beams at one slot, then one at the other two delays. The remaining probes come from conditional GPS.

| Delay | AC-Bayes coverage | Tuned mix coverage | AC-Bayes loss | Tuned mix loss |
|---:|---:|---:|---:|---:|
| 1 | 97.36% | 95.06% | 0.442 dB | 0.532 dB |
| 5 | 93.22% | 91.66% | 1.348 dB | 1.183 dB |
| 24 | 90.95% | 90.63% | 1.535 dB | 1.367 dB |

At 24 slots the Gaussian gate never activates. Omitting Scenario 39 reverses the coverage ranking against the circular EKF. The new six-comparison inference family overlaps the previous analysis. Its smaller one-slot adjusted probability does not provide independent confirmation.

- [Gate and horizon replays](results/review_v11/variants.csv) · [GPS timing](results/review_v11/clocks.csv) · [Training search](results/review_v11/tuning.csv)
- [Paired blocks](results/review_v11/blocks.csv) · [Uncertainty](results/review_v11/paired.csv) · [Scenario scores](results/review_v11/scenario.csv) · [Omission checks](results/review_v11/influence.csv)
- [Surrogate decomposition](results/review_v11/decomposition.csv) · [Paired wins and losses](results/review_v11/mechanism.csv)

## Synthetic replication

The [five-seed experiment](results/review_v11/seeds.csv) uses zero history at startup, 0.75 m GNSS noise and two blockage settings, with and without panel offsets and probe noise. The [runner](src/replication_v11.py) and protocol were committed at 79f1a86 before execution. The analytical tracker reached 82.67% versus 76.59% for the simulated hybrid. The mean paired gain from unrounded values is 6.07 pp. The [drive rows](results/review_v11/replication.csv) share random draws within seed. They do not represent 1,280 independent drives.

### Earlier simulation

The [prospective protocol](paper/CONFIRMATION_V10.md) and [runner](https://github.com/moazzem-hossain-majumder/DeepSenseV2V/tree/aff393dd2e8fd649338ee40cb4b5a97a08ef9b0b) preceded the new simulation. Across eight settings with 64 drives per setting, the analytical tracker averaged 81.00% against 72.56% for the simulated hybrid. [Condition results](results/review_v10/confirmation.csv) use seed 91478261. Within each setting the two methods share drives. Turning blockage on consumes additional random draws, so reusing the seed does not ensure identical trajectories across settings. These data cannot establish field generalization.

The original simulator uses the first available finite differences for missing initial values. A [post hoc sensitivity check](results/review_v10/startup.csv) uses zeros for unavailable history, including delayed features. With the same RF realizations, mean coverage reached 81.91% and 74.79% respectively. Both versions favor the analytical tracker at each setting. The simulation uses an array-response kernel and different GPS preprocessing from the road tracker.

## Reproduce the review

Use Python 3.11 with the project requirements and pytest. The manuscript checks require pandas. The public suite also uses PyTorch and the research dependencies. Run from the repository root.

```sh
python -m src.verify_manuscript_numbers_v9
python -m pytest -q -m "not local_data and not cuda" tests
```

The verifier compares reported table entries and selected headline values with checked-in evidence. The tests also reconstruct the internal block contrasts, check startup causality and verify the archives. No raw road data are needed for these checks. To replay the synthetic runs, use the following in a separate checkout. These commands regenerate the CSVs and use CUDA when available.

```sh
python -m src.confirmation_v10
python -m src.startup_v10
python -m src.replication_v11
```

Run `python -m src.analysis_v11` with the public CSVs to regenerate the scenario means, contrasts, omission checks, seed summary and Figure 2. The table verifier also checks every new table body against `src/tables_v11.py`. With Matplotlib installed, `python -m src.make_figures_v9` regenerates all four current figures from public evidence. Figure 4 uses [per-scenario exceedance counts](results/review_v11/tails.csv) at thresholds in tenths of a dB. To rebuild those counts with the local road inputs, run `python -c "from src.make_figures_v9 import export_tails; export_tails()"` first.

The local road replay requires the original scenario files, processed locked windows, selection_v5 regressors and feedback_v8 fold caches. These are excluded from Git. Run `python -m src.road_v11` followed by `python -m src.analysis_v11` to reconstruct the current road comparisons. Run `python -m src.review_v10` to reconstruct the fixed-policy decisions, compare link and transition tables and regenerate sensitivity CSVs. Run `python -m src.streaming_v9` for batched versus streaming checks. The timing measurements depend on CPU and workload. The repository does not provide a one-command rebuild from raw road data.

To recreate the review bundle with Tectonic and the checked-in figures, run `python -m src.package_review_v10`. It verifies the numerical tables, compiles both TeX files under .project-local/build11 and replaces the current PDFs and ZIPs. Earlier research scripts below concern archived work.

## Earlier experiments and evidence

Run the following from the root with requirements-ci.txt installed. The full suite also requires PyTorch and the remaining research dependencies.

```sh
python paper/internal_review/feedback.py
python paper/internal_review/selection.py
python paper/internal_review/mechanism.py
python -m pytest -q -m public_evidence tests/test_feedback_v8.py tests/test_mechanism_v6.py tests/test_selection_v5.py tests/test_internal_evidence.py tests/test_posthoc_v3.py tests/test_joint_v4.py
```

- [Build the archived discussion paper](paper/internal_review/README.md) · [Inference and benchmark code](src/serve_v5.py) · [Initial study](results/selection_v5/README.md) · [Extension reconstruction](src/rebuild_v6.py)
- [Original five-row comparison](results/locked_eval_v1/test_summary.csv) · [Retrospective controls](results/review_v3/README.md) · [Earlier development experiments](results/review_v2/README.md)
- [Local search](results/joint_v4/README.md) · [Synthetic sensitivity](results/dhaka_v2/README.md) · [Historical project notes](docs/historical/README.md)
