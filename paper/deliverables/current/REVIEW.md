# Independent review package: Closed-loop multi-panel V2V beam management (Phase 1--6)

Read `DeepSense-V2V.pdf` first (and `supplement.pdf` for formal proofs of Propositions 1--2, per-scenario breakdowns, RGB-to-RF clock audit, external-baseline Romano--Wolf FWER p-values, full 8-condition held-out 3GPP tables, $\rho_0\in\{8,15\}\db$ CRC saturation results, empirical hardware-floor Doppler-SINR and path-loss sensitivity, and training-only structural ablations). Prior `v8` and `v6` deliverables are preserved under `paper/deliverables/archive/`.

## Key Technical Components
1. **Phase 1 (`results/phase1_v9`):** Fixes the weak-lookup GPS guide in `menu_hybrid{1,5,24}` and evaluates 4-panel particle filters alongside all `feedback_v8` controls.
2. **Phase 2 (`results/phase2_v9`, `src/imm_bayes_v9.py`, `src/ablation_train_v9.py`):** Replaces the hard `3 m/s` heading switch with a continuous logistic speed-gated two-mode adaptive circular heading filter (`AC-Bayes` / `imm_*` keys), source-only empirical+Toeplitz 256-beam kernel (`fit_beam_kernel`), lag-and-speed-aware Bayesian RF+GPS fusion with monotone submodular greedy selection (`0.217 ms/frame` CPU; Proposition 1), closed-loop observable-outage Online CRC (`imm_bayes_crc_track`; Proposition 2), calibrated Static Split-Conformal (`static_crc_track`), Romano--Wolf stepdown FWER inference (`romano_wolf_stepdown`), and training-fold structural ablations (`ablation_train.csv`).
3. **External Baselines (`src/external_baselines_v9.py`):** Verifies raw RGB-to-RF offsets across Scenarios 36--39 (`rgb_timestamp_audit.csv`, $\ge 1.269\text{ s}$ shifted causal margin) and evaluates causal Vision+GPS+RF CNN-GRU (`vis_gru_rf_gps{1,5,24}`), Angle-Relative Transformer (`trans_rf_gps{1,5,24}`), Angle-Relative GRU (`res_gru_rf_gps{1,5,24}`), Absolute-Beam GRU (`gru_rf_gps{1,5,24}`), Circular EKF (`ekf_rf_gps{1,5,24}`), contextual LinUCB (`linucb_rf_gps{1,5,24}`), and UCB Bandit (`ucb_bandit{1,5,24}`) on the identical 46,720 train / 16,796 test windows, with 4,000-draw Bonferroni ($m=21$) and Romano--Wolf FWER inference (`external_paired.csv`).
4. **Phase 3 (`results/phase3_v9`, `src/sim_3gpp_v2v_v9.py`, `src/link_budget_v9.py`):** Range-calibrated link budgets + path-loss/shadowing sensitivity, gain-invariant empirical hardware-floor SINR with 62.64 GHz Doppler ICI and beam-switching overhead (`link_budget_empirical_doppler.csv`), 533-event panel handover recovery, and zero-leakage 3GPP TR 37.885 transfer (`seed=202601` 16-drive tuning selecting frozen params -> `seed=202699` 48-drive held-out evaluation across all lags $L\in\{1,5,24\}$ with causal 1-s noise-envelope kinematic filtering).

## Verification

```sh
python -m pytest -q tests/test_phase3_v9.py tests/test_phase2_v9.py tests/test_phase1_v9.py tests/test_feedback_v8.py
```
