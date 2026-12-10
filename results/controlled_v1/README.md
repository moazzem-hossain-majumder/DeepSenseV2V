# Controlled K20 development run, 10 December 2026

The [frozen design](../../paper/CONTROLLED_V1.md) defines the comparison. All 144 neural fits completed on an RTX 4060. The eight isolated shards contain 54,604 training and 16,643 validation windows. No calibration or test windows enter the comparison. The development scenarios have already informed earlier work.

The primary uniform3 fusion model scored 71.707%, versus 78.368% for matched GPS and 83.032% for the spread reference. Pair loss gave the highest secondary fusion result at 75.142%. Mean pooling removes view and temporal distinctions, so these findings concern this representation.

The secondary GPS control maximized training coverage over 15,504 possible rank sets per fold. It achieved 84.167% macro success (+1.135 percentage points, descriptive paired block range +0.800 to +1.611). Mean loss fell from 4.802 to 4.678 dB. The best possible success using all 20 candidates was 84.751%. The fixed selector recovered 252 misses and lost 52 successes, improving 10 of 11 blocks. These counts weight windows equally, while reported percentages weight scenarios equally. One block in Scenario 37 lost one net success. An independent bitset implementation reproduced every training choice. This is a development finding about GPS rank selection. It does not demonstrate visual improvement or generalization to independent drives.

Run from the repository root with the original local data, feature receipts and Stage 44 reference files. Use Python 3.11 with CUDA PyTorch 2.5.1. The export verifies cached shards on resume. Training skips completed checkpoints under the same source and input receipt hashes.

```
python -m src.dev_export
python -m src.controlled_v1
python -m src.controlled_score
python -m src.verify_controlled
python -m unittest discover -s tests -p test_dev_controls.py
```

See summary.csv for scenarios and paired contrasts in percentage points, blocks.csv for seed-level counts, paired_audit.csv for transitions and evaluation.json for zero-based ranks and checkpoint hashes. The ceiling uses all twenty and is infeasible under the five-beam budget. Seeds are averaged within windows. Block resampling cannot establish independent-drive uncertainty.
