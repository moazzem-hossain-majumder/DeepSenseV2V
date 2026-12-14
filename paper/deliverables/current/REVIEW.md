# Independent review of closed-loop multi-panel V2V beam management (Phase 1--4)

Read `DeepSense-V2V.pdf` first (and `supplement.pdf` for per-scenario breakdowns, simultaneous Bonferroni CIs, full 8-condition 3GPP phase tables, and $\rho_0=8\text{ dB}$ CRC results). Prior `v8` and `v6` deliverables are preserved under `paper/deliverables/archive/`. This revision reflects the Phase 1--4 IEEE TVT upgrade:

1. **Phase 1 (`results/phase1_v9`):** Fixes the weak-lookup GPS guide in `menu_hybrid{1,5,24}` and tests 4-panel-consistent particle filters alongside all `feedback_v8` references.
2. **Phase 2 (`results/phase2_v9`):** Replaces the hard `3 m/s` heading switch with a continuous 2-mode circular IMM heading filter (`imm_heading_filter`), source-only empirical+Toeplitz 256-beam kernel (`fit_beam_kernel`), lag-and-speed-aware Bayesian RF+GPS fusion with monotone submodular greedy selection (`imm_bayes{1,5,24}`, `0.169 ms/frame` CPU), and strictly closed-loop observable-outage Online Conformal Risk Control (`imm_bayes_crc_track`, evaluated at $\rho_0\in\{8,15\}\text{ dB}$). Hyperparameters were selected strictly on cross-fitted training folds (`choice.json`), and pairwise tests include simultaneous Bonferroni-adjusted block-bootstrap CIs (`paired.csv`).
3. **Phase 3 (`results/phase3_v9`):** Adds range-calibrated spectral efficiency & outage ($\rho(r_i)$), 533-event panel-handover recovery analysis, and an independent 48-drive 3GPP TR 37.885 simulator sweeping GNSS noise $\sigma_p\in\{0.25,0.75,1.5,2.5\}\text{ m}$ and Markov NLoS blockage $p_{\mathrm{blk}}\in\{0.0,0.25\}$ with causal GNSS jitter estimation.

## Verification

```sh
python -m pytest -q tests/test_phase3_v9.py tests/test_phase2_v9.py tests/test_phase1_v9.py tests/test_feedback_v8.py
```
