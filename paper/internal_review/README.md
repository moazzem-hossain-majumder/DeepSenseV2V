# Internal manuscript for research discussion

[Read the PDF](research.pdf) · [Edit the LaTeX source](research.tex) · [Inspect the pool ceiling](ceiling.csv)

Codex generated the text for internal review. Keep this separate from the [TVT author template](../TVT/author_template.tex). The [journal's instructions, Rule 9](https://vtsociety.org/publication/ieee-transactions-vehicular-technology/guidelines-authors/instructions) require human authors to generate the article content and disclose AI editing. This draft has no author byline, affiliation or publication status.

The primary comparison uses [recorded test aggregates](../../results/locked_eval_v1/test_summary.csv). The [guarded exchange](../../results/robust_swap_v1/README.md) uses development validation. The [simulation appendix](../../results/dhaka_v2/README.md) reports conditional synthetic effects. The additional fixed-pool analysis is retrospective and does not alter any frozen evaluation.

## Check the calculation

The ceiling for scenario s is one minus the share of windows where the entire fixed pool misses the threshold. The pool contains all five starting choices. Even a selector with measured powers can gain at most 801 windows over GPS inside that same pool. F14 gained 901 net on average. The equal-scenario difference from the ceiling is +0.265 percentage points before rounding, with differences ranging from −3.178 to +2.112. No block-level interval is available for this contrast. This calculation does not compare F14 with every possible 64-beam generator.

From the repository root run

```sh
python paper/internal_review/evidence.py
python paper/internal_review/plot_blocks.py
python -m pytest -q tests/test_internal_evidence.py
cd paper/internal_review
tectonic research.tex
```

The scripts need NumPy, pandas and Matplotlib. The public [scenario records](../../results/locked_eval_v1/test_scenarios.csv) and [synthetic summary](../../results/dhaka_v2/summary.csv) supply the two new plots. The excerpt in block_evidence.csv comes from [the block audit](../../results/final_audit/per_block_locked_test.csv). The PDF can also be compiled with the included figures and references.bib alone. No private dataset or model files are needed.
