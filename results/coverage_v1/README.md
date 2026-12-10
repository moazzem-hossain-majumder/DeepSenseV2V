# Five-beam coverage and context-dependent spacing

The expanded policy scored 84.55116% across the four validation scenarios, below the no-speed benchmark of 84.76782% by 0.21666 percentage points (descriptive paired 95% block range −0.51493 to +0.04987). It gained 38 windows and lost 75. Average deficit increased from 4.59489 to 4.62291 dB. It improved only Scenario 37. The reference remains unchanged.

The original 22-action menu under matched settings scored 84.71495%. The expanded 58-action policy beat both the fixed training-best action (84.11809%) and the additive beam reward (83.58857%). The latter achieved lower mean power deficit at 4.57850 dB. Joint success and deficit measure different outcomes.

The model chose a new spacing pattern 3,312 times in 16,643 windows. Replaying all action sets against archived validation power profiles showed that both menus could cover exactly the same windows if an oracle selected the best action. Feasible counts were 4,687, 4,856, 2,810 and 2,329 in scenarios 36 through 39 respectively. The expanded menu contains the original menu. No previously infeasible window became feasible. This is a post-scoring diagnostic, not a deployable policy. Different groupings might still make the right action easier to select, but that did not translate to a higher score here.

Future work should address prediction errors within the original menu, for example a training-only comparison of a conservative switching threshold against the archived no-speed policy. No calibration or test data were used. All results are exploratory.

See the [protocol](../../paper/COVERAGE_V1.md), [summary](summary.csv) and [paired counts](blocks.csv). Contrasts are coverage minus the row method. Expanded choice counts repeat across methods and should be summed over one method only. With the original local inputs and ablation archives, run python -m src.coverage_v1, python -m src.coverage_score and python -m unittest discover -s tests -p test_coverage_v1.py. The three tests cover reward semantics, wrapping and fallback, training settings and validation replay.
