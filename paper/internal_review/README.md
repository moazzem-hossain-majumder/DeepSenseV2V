# Feedback study revision

Use [the new evidence](../../results/feedback_v8/README.md) and run python paper/internal_review/feedback.py before rebuilding both TeX files and discussion.py. The older comparisons below are retained in the supplement.

# Internal manuscript for research discussion

[Read the PDF](research.pdf) · [Edit the LaTeX source](research.tex) · [Inspect the pool ceiling](ceiling.csv)

The [discussion copy](../deliverables/current/DeepSense-V2V.pdf) uses the same analysis and omits the internal cover label and provenance note. Both versions are AI-generated working documents for feedback. Run `python paper/internal_review/discussion.py` to build the discussion PDF and standalone LaTeX archive in `paper/deliverables/current` with Tectonic. The [comparison audit](../../results/review_v2/README.md) explains which calculations require the private measurements.

Codex generated the text for internal review. Keep this separate from the [TVT author template](../TVT/author_template.tex). The [journal's instructions, Rule 9](https://vtsociety.org/publication/ieee-transactions-vehicular-technology/guidelines-authors/instructions) require human authors to generate the article content and disclose AI editing. This draft has no author byline, affiliation or publication status.

The [48-policy extension](../../results/mechanism_v6/README.md) checks the motion horizon, candidate restrictions, selective thresholds and influence of individual recordings. The [delayed study](../../results/selection_v5/README.md) compares 19 policies on development blocks after training-only selection. The original five-row comparison uses [recorded test aggregates](../../results/locked_eval_v1/test_summary.csv). The [guarded exchange](../../results/robust_swap_v1/README.md) uses development validation. The [simulation appendix](../../results/dhaka_v2/README.md) reports conditional synthetic effects. The additional fixed-pool analysis is retrospective and does not alter any frozen evaluation.

## Check the calculation

The ceiling for scenario s is one minus the share of windows where the entire fixed pool misses the threshold. The pool contains all five starting choices. Even a selector with measured powers can gain at most 801 windows over GPS inside that same pool. F14 gained 901 net on average. The equal-scenario difference from the ceiling is approximately +0.265 percentage points, with differences ranging from −3.178 to +2.112. The [paired block interval](../../results/review_v2/replay_intervals.csv) spans −2.46 to +1.87 points. Exact enumeration of the empirical resampling distribution also spans zero. This calculation does not compare F14 with every possible 64-beam generator.

From the repository root run

```sh
python paper/internal_review/audit.py
python paper/internal_review/controls.py
python paper/internal_review/followup.py
python paper/internal_review/pipeline.py
python paper/internal_review/frontier.py
python paper/internal_review/selection.py
python paper/internal_review/mechanism.py
python paper/internal_review/evidence.py
python paper/internal_review/plot_blocks.py
python -m pytest -q tests/test_internal_evidence.py
cd paper/internal_review
tectonic research.tex
tectonic supplement.tex
python discussion.py
```

The scripts need NumPy, pandas and Matplotlib. The public [scenario records](../../results/locked_eval_v1/test_scenarios.csv) and [synthetic summary](../../results/dhaka_v2/summary.csv) supply the two new plots. The excerpt in block_evidence.csv comes from [the block audit](../../results/final_audit/per_block_locked_test.csv). The [current package](../deliverables/current) includes separate self-contained source archives for the main paper and supplement. PAE denotes F14. See the [joint search](../../results/joint_v4/README.md) and the [post hoc audit](../../results/review_v3/README.md). No private dataset or model files are needed.
