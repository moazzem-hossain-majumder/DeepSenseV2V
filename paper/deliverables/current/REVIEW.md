# Independent review of closed-loop multi-panel V2V beam management (Phase 1--4)

Read `DeepSense-V2V.pdf` first. Prior `v8` and `v6` deliverables are preserved under `paper/deliverables/archive/`. This revision reflects the Phase 1--4 IEEE TVT upgrade:

1. **Phase 1 (`results/phase1_v9`):** Fixes the weak-lookup GPS guide in `menu_hybrid{1,5,24}` and tests 4-panel-consistent particle filters alongside all `feedback_v8` references.
2. **Phase 2 (`results/phase2_v9`):** Replaces the hard `3 m/s` heading switch with a continuous 2-mode circular IMM heading filter (`imm_heading_filter`), source-only empirical+Toeplitz 256-beam kernel (`fit_beam_kernel`), lag-and-speed-aware Bayesian RF+GPS fusion with monotone submodular greedy selection (`imm_bayes{1,5,24}`, `0.219 ms/frame` CPU), and observable-outage Online Conformal Risk Control (`online_crc_eval`). Hyperparameters were selected strictly on cross-fitted training folds (`choice.json`).
3. **Phase 3 (`results/phase3_v9`):** Adds range-calibrated spectral efficiency & outage ($\rho(r_i)$), 533-event panel-handover recovery analysis, and an independent 48-drive 3GPP TR 37.885 simulator sweeping GNSS noise $\sigma_p\in\{0.25,0.75,1.5,2.5\}\text{ m}$ and Markov NLoS blockage $p_{\mathrm{blk}}\in\{0.0,0.25\}$.

## Verification

```sh
python -m pytest -q tests/test_phase3_v9.py tests/test_phase2_v9.py tests/test_phase1_v9.py tests/test_feedback_v8.py
```
