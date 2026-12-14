# Heading, feedback and acquisition cost

[Decision protocol](../../paper/FEEDBACK_V8.md) at af36736 · [frozen choice and code](https://github.com/moazzem-hossain-majumder/DeepSenseV2V/tree/33055d4) · [training](train_summary.csv) · [re-evaluation](test_summary.csv) · [paired uncertainty](paired.csv) · [link proxies](link.csv) · [external task](external.csv)

The 13 test blocks were examined under earlier protocols. The comparison reuses 16,796 targets on those blocks with 24-row GPS delay. There is no independent delayed test set. Training excludes the predicted scenario for each fold, but the global choice uses all scenarios' training folds. Earlier development results motivated the heading rule. No calibration scoring was performed. The paper and supplement separate the different populations.

## Reading the results

- Rank the 24-row controls and GPS-only policies using equal-scenario training coverage percentage minus twice uncapped mean deficit. Ignore full-sweep starts and faster feedback when selecting. menu_conditional won. The menu regressor, angle correction and option shifts are inherited from v5. Only the ordering changes. It uses the most recent accepted displacement of at least 3 m below 3 m/s, reverting to the segment if there is no accepted displacement yet. Above or at 3 m/s its outputs are unchanged. The held estimator has access to a longer history within each block.
- instant, held and conditional are 72-sector near/far lookup tables with source-only counts. nearest selects five adjacent ranks. exchange is the v5 delayed common configuration. joint optimizes expected maximum over five categorical draws and decodes without repeats. For each target fold, grid entries in fold*.json are the three inner scores in ascending source scenario order. Seed zero labels a single implementation, including the particle rule with fixed internal random stream.
- RF suffixes are row lags. The first L rows of each sequence initialize L chains. cold, particle, fixed_mix and hybrid use five training-selected beams during initialization. warm measures 256 beams for each of those first L rows. The local policy never leaves its winning panel. The fixed hybrid keeps three local beams and fills from conditional lookup. The adaptive variant keeps three when speed is below 3 m/s, the heading cosine is below 0.866 or probe peak minus median is below 1 dB, and one otherwise. rf_exchange substitutes the exchange list at lag 24. Startup rows are charged but unscored. Short RF delays assume feedback has arrived in time.
- slow is below 0.5 m/s, mid is 0.5 to below 3, moving is at least 3. crossing is a separate overlapping group whose eight segment speeds straddle 3. In the block files raw, held and conditional are counts of geometric exclusions shared across policies. Sum once per block using method fixed and the relevant group. Intervals are method minus reference, paired by block within each scenario. Simultaneous ranges cover all policies against three references separately per group and metric. They omit selection and training uncertainty.
- Link rows use hypothetical best-beam SNR. Average over seeds within scenario before averaging scenarios. 0 dB outage, 100 microseconds per probe and a 100 ms frame are assumptions. No absolute SNR, hardware latency or delivery outcomes are measured. Adaptive probe counts use lookup uncertainty and carry no conformal guarantee.
- [SSP-Raymobtime](https://github.com/lasseufpa/SSP-Raymobtime) supplies the independent simulation. The script checks the two NPZ containers and uses amplitude magnitudes. No simulated row is used for the V2V policy ranking. Coordinate neighbors and beam-pair selection differ from mobile receiver heading and closed-loop tracking. The external check supports only a comparison of candidate restriction effects.

## Verification

With requirements-ci.txt installed, run the public replay from the repository root.

```sh
python paper/internal_review/feedback.py
python -m pytest -q -m public_evidence tests/test_feedback_v8.py
```

The original execution used Python 3.11, PyTorch 2.5.1 with CUDA 12.1 on RTX 4060, NumPy 2.4.6, pandas 3.0.3 and scikit-learn 1.9.0. Private raw GPS files, isolated_v1 and locked_eval_v1 shards, and selection_v5 models are required for a full local replication. These are excluded from Git. Use a separate reproduction checkout with original artifacts restored. Preserve the public results for comparison elsewhere in that checkout, and point the new output paths at fresh directories. Existing receipts skip training and the scorer refuses to overwrite test_blocks.csv. The individual steps were executed here. A full fresh rebuild of historical dependencies has not been run.

1. Run src.feedback_v8 to fit source-only lookup and neural models.
2. Run src.replay_v8 train and verify the selected ID before any re-evaluation.
3. Run src.external_v8 for the separate simulation task using the two local NPZs or the provider download.
4. Run src.replay_v8 test and src.inference_v8 once, then the public replay. Invoke each src module via python -m. Do not use the results for additional held-out selection.
