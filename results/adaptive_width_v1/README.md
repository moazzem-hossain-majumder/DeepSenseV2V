# Adaptive width development results

The speed-based selector scored 84.2609% versus 84.1667% for optimized K20. The paired difference of +0.0942 percentage points has a descriptive 95% block resampling range of −0.1545 to +0.3570. Across 16,643 windows it gained 93 and lost 84. Mean best-of-five loss decreased from 4.678 to 4.558 dB. The speed rule improved Scenarios 38 and 39, tied 37 and declined on 36. Seven blocks improved, three declined and one tied. All rate summaries assign equal weight to scenarios.

Five probes were kept throughout. The speed rule needed only the first 20 ranks on 9,404 windows and up to 32 on 7,239. No selected action required 48 or 64. Pooled wider search and speed-only K20 scored 84.0928% and 84.0919%. The secondary distance-conditioned K20 rule scored 84.2624%, effectively matching the primary without widening. Widening that distance rule scored 84.0336%. The local exchange search does not guarantee a global optimum beyond K20.

Keep optimized K20 as the reference. The small change is inconclusive on these reused development blocks. A future comparison should include distance-conditioned K20 and evaluate power loss alongside success. Calibration and final test remain reserved.

See [design](../../paper/ADAPTIVE_WIDTH_V1.md), [all contrasts](summary.csv) and [paired counts](blocks.csv). Reproduce with the isolated v1 shards and previous control results using python -m src.adaptive_width, then python -m src.adaptive_score. Run python -m unittest discover -s tests -p test_adaptive_width.py for synthetic selection and independent speed and beam replay. Fold JSON files contain the frozen cut points, rank choices and input receipt hashes.
