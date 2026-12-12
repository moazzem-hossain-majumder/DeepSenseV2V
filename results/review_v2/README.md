# F14 comparison and computational audit

[Review design](../../paper/REVIEW_V2.md) · [Manuscript](../../paper/internal_review/research.pdf) · [Locked test](../locked_eval_v1/test_summary.csv) · [Development contrasts](development.csv)

F14 remains the primary GPS policy. No new policy was trained on or evaluated against calibration or test outcomes. All new comparisons are exploratory. The retrospective replay reuses recorded outcomes, including held-out profiles, only for existing frozen decisions and fixed-pool diagnostics.

## What another reader can verify

Run `python paper/internal_review/audit.py` from the repository root. The standard-library implementation recomputes the equal-scenario results, counts, development comparisons, stopping rules and exact empirical bootstrap percentiles. It enumerates multiplicities of whole-block samples, including each ordered sample's multiplicity, and uses inverse-CDF percentiles. The separate NumPy implementation takes 4,000 draws with linear percentile interpolation. Their limits need not coincide. Neither method creates independent drives. Both analyses were implemented by the same assistant.

- [Replay](replay.csv) records the full-sample means for each recording block. Powers are deficits relative to the best of 256 measured beams. Rates use percent units. Recovery counts average across seeds for F14. Slots are zero-based. [Replay intervals](replay_intervals.csv) subtract the named control from F14. The original locked block CSV used seed 218. The replay verifies all three-seed averages against the separate final audit.
- [Development blocks](development_blocks.csv) retain the seed and block identifiers. Seed 0 denotes a deterministic method. Average windows within scenario and then average scenarios equally. [Seed estimates](development_seeds.csv) separate training variation from sampling variation. In development.csv every delta subtracts F14 from the row. The intervals are descriptive, marginal and paired.
- [Exchange accounting](exchange.csv) sums changes over decisions including repeated histories across seeds. Binary utilities count successes. Capped utilities use dB. Hidden counts require joint removal cost to exceed summed single costs by more than 1e-6. The overlap is the amount of removal loss restored by additions before exceeding the original maximum. The realized change equals gain minus joint cost plus overlap.
- [Checkpoint replay](verified.csv) records one row per independent fit and a SHA-256 hash of the local checkpoint. Each ce or rank JSON records the selected epoch and the training and inner losses by epoch. The source checksum covers the training entry point. [Environment](environment.json) records further dependencies. A patience stop measures an inner validation plateau and cannot establish global convergence.
- [CPU timing](timing.csv) uses seed 218, the four folds, post-warm-up histories already assembled, one thread per estimator and numerical library, five warm-up calls and 50 measured single-window calls per fold and method. It includes GPS feature construction, tree prediction, and decision decoding. Excludes sensing, communications, model loading, sequence assembly and RF switching. RSS and peak working set include the interpreter, libraries, both models and data. Protocol-5 serialized model bytes measure a different quantity. The sum of tree depths bounds path comparisons per forecast, excluding preprocessing, output accumulation and template scoring. [Concurrent timing](timing_concurrent.csv) was taken during model training and selector construction.
- The selected model files, per-window choices and private measurements stay local. The public audit checks agreement between artifacts, not whether raw sensor measurements or the pre-existing split are correct.

## Local rerun

Use a separate checkout with the original processed training, development and locked shards, trajectory choices, frozen checkpoints, stage 44 verification profiles and other local prerequisites from the parent project. Only load trusted local checkpoints. Run without Python optimization so assertions remain active. Keep existing published records intact. A fresh run needs a clean output directory and separate cache. Running with the archived receipts but without the local cache fails verification by design. To relocate the outputs in a clean checkout, rename the existing results/review_v2 directory before rerunning the commands.

```sh
python -m src.attention_review
python -m src.review_select
python -m src.review_replay
python -m src.review_verify
python -m src.review_score
python -m src.review_timing
python paper/internal_review/audit.py
python paper/internal_review/controls.py
python -m pytest -q tests/test_review_v2.py tests/test_internal_evidence.py
```

The attention jobs require a CUDA GPU with BF16 support. An interrupted rerun resumes at a completed model boundary. Floating-point behavior and timings can differ across hardware and library versions. The concurrent timing file is a secondary diagnostic from this run. A sequential rerun produces the primary timing file.
