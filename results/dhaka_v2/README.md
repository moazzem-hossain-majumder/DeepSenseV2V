# Dhaka v2 · Synthetic robustness benchmark

**Use this experiment to identify failure modes.** The simulator uses four approximate road sketches and a specified channel model. It cannot verify performance on independent drives, reproduce a measured Dhaka channel or establish deployment readiness. The primary real-data model remains F14. Keep these scores separate from the DeepSense results.

[Protocol](../../paper/DHAKA_V2.md) · [Table X](../../paper/TVT/tables/tab10_dhaka.tex) · [Paired results](summary.csv) · [Track records](tracks.csv) · [Run receipt](receipt.json) · [Offline replay](replay.html)

## What changed

The [original export audit](../robust_swap_v1/simulation.json) found samples spaced 5 or approximately 432 seconds apart and front/back ambiguity. This version generates new trajectories at 100 ms intervals. It retains only latitude and longitude pairs from the user's four route sketches in the Dhaka framework, revision 2dec219. It leaves previous exports alone. The [route file](../../paper/dhaka_routes_v2.json) contains no recorded vehicle histories.

| Synthetic condition | Geometry | GPS trajectory | F14 | Guarded swap |
|---|---:|---:|---:|---:|
| Direct only, ideal GPS | 0.014 | 0.594 | 0.596 | 0.566 |
| Multipath, ideal GPS | 0.014 | 0.594 | 0.596 | 0.566 |
| Reference | 0.400 | 1.077 | 1.132 | 1.070 |
| GPS error of 2 m | 10.307 | 16.623 | 14.205 | 10.812 |
| Direct attenuation | 2.123 | 2.710 | 2.758 | 2.700 |
| Mounting error of +7° | 5.982 | 1.800 | 1.898 | 2.640 |
| Combined stress | 12.589 | 16.009 | 14.414 | 12.310 |
| Reversed within-panel order | 10.411 | 8.433 | 8.428 | 8.465 |

Entries are mean best-of-five loss in dB relative to the strongest of 256 simulated beams. Lower is better. The fixed forward control, exact-best inclusion, coverage and severe misses are in the CSVs. The two ideal-GPS rows agree to displayed precision for the four policies. Weak reflections rarely change the best nearby beams under these assumptions.

- Geometry leads in the reference case at 96.12% within 3 dB, versus 92.88% for F14. F14 has 0.055 dB more loss than trajectory GPS. The reference result provides no evidence of a general learned advantage.
- Under 2 m GPS error the guard reduces F14 loss by 3.393 dB with paired 95% range [2.735, 4.064] for the reduction. Coverage increases by 10.97 points to only 41.81%. Geometry still has lower mean loss at 10.307 dB.
- With mounting error alone, the guard increases loss by 0.742 dB [0.597, 0.911] and loses 8.27 coverage points. Under combined stress it reduces loss by 2.104 dB, but coverage remains only 27.92%. A fixed guard is sensitive to the type of mismatch. No deployment rule was tuned from these outcomes.

## Design and checks

- Four route sketches × eight tracks, alternating following and passing. Coordinates are projected locally in north/east meters, smoothed on a 1 m grid with a Gaussian of width 110 m and interpolated using an arc-length spline. Track seeds start at 72410. A passing vehicle uses an adjacent 3.6 m lane. Nominal speeds are 14–21 m/s on expressway sketches and 6–9 m/s on urban sketches. These are procedural motions. Smoothing can move paths off the underlying road.
- Each 200-frame track yields 179 overlapping forecasts using nine observations at 200 ms spacing and a 500 ms target. That gives 5,728 windows per condition and 45,824 paired condition-windows across eight cases. The same 32 tracks and standardized noises are reused. GPS errors are Gaussian with lag-one correlation 0.9 per 100 ms step. Reference standard deviation is 0.25 m per coordinate per vehicle. The combined case changes it to 2 m, attenuates the direct component by 25 dB during seconds [6,14) and adds 7° yaw.
- The [channel](../../src/dhaka_channel.py) uses four directional panels at 0°, 90°, 180° and 270° clockwise from forward. Each uses 64 bin centers across ±45°, 16 half-wavelength elements, a normalized squared array response and an assumed quadratic element attenuation capped at 35 dB. Angles are local to each panel. ID 0 is the first front beam. The reversed case flips indexing within each panel while holding forecasts fixed. The physical beam mapping of the original hardware remains unverified.
- A 30 dBm source, wavelength 5 mm, free-space spreading and 0.015 dB/m absorption define nominal path powers. Two fixed point scatterers have 9 and 13 dB extra attenuation. Incoherent linear powers are summed before conversion to dBm. Blockage affects only the direct path. There is no calibrated material, receiver noise, Doppler, phase, building map or antenna measurement model. Power deficits cannot estimate throughput, connectivity or absolute field power.
- The RTX 4060 generated the channel and evaluated guarded exchanges. The archived sklearn trees ran on CPU. All four fold models see every track. F14 and its guarded extension use seeds 218, 42 and 7. The guard retrieves only other-scenario training profiles. No new training, calibration or test scoring. Predictions were saved before power calculation. The run checked 32 GPU swap decisions per fold against CPU and two tracks each under direct and combined conditions against CPU channels.
- Each row of [tracks.csv](tracks.csv) represents one model configuration and track. Zero in a seed or fold field denotes an inapplicable grouping. Aggregate across configurations within track first. [summary.csv](summary.csv) reports method minus reference, paired on tracks, with descriptive 2.5th and 97.5th percentiles from 4,000 resamples of eight tracks within each route, seed 218. These reflect generated track variability conditional on four fixed sketches. They exclude uncertainty about the channel assumptions. The [protocol](../../paper/DHAKA_V2.md) and results share a commit, with no external preregistration.

## Reproduce or inspect

Open the downloaded [replay.html](replay.html) locally. It embeds two illustrative Airport tracks from fold 36, seed 218, with all eight interventions. Scrub the timeline or play. The plot uses target deficits rounded to 0.01 dB. The cards show single forecasts, whereas Table X averages over all tracks and model configurations.

From the repository root with Python 3.11, PyTorch, NumPy, pandas, SciPy and pytest, run the following public checks. They regenerate the synthetic powers and verify both CSVs using [synthetic choices](synthetic_ids.npz). This tests scoring without retraining or rerunning private models.

```sh
python -m src.dhaka_replay
python -m pytest -q tests/test_dhaka_v2.py
python -m src.dhaka_view
python -m src.dhaka_table
python -m src.dhaka_export new_export --device cpu
```

For GPU export use `--device cuda` and a fresh directory. Each of the eight regenerable NPZ files includes GPS histories, history and target indices, seconds, positions, headings, scatterers, routes, sweep powers and best IDs. GPS order is receiver latitude/longitude followed by transmitter latitude/longitude. Use only observed histories as predictor inputs. True states and powers are diagnostics. The roughly 100 MB of regenerated exports are kept out of Git.

To repeat full model inference in a separate working copy with the original trusted checkpoints, development training shards and CUDA, run the following. This rewrites local benchmark outputs. The receipt contains execution hashes rather than a promise of byte-identical files on other machines.

```sh
python -m src.dhaka_run
python -m src.dhaka_score
python -m src.dhaka_replay --pack
python -m src.dhaka_view
python -m src.dhaka_table
```

Optional integration uses `python -m src.dhaka_install PATH_TO_SIMULATOR_ROOT` once. This adds a standalone replay at `/dhaka-v2.html` on the existing server and a local `run_dhaka_v2.py` launcher that points to this checkout. Pass an absolute new export directory to the launcher. The legacy generator and original website remain available separately.
