# Independent review package: Closed-loop multi-panel V2V beam management (Phase 1--5)

Read `DeepSense-V2V.pdf` first (and `supplement.pdf` for per-scenario breakdowns, external-baseline Bonferroni CIs, full 8-condition held-out 3GPP tables, $\rho_0\in\{8,15\}\db$ CRC saturation results, path-loss/shadowing sensitivity, and training-only structural ablations). Prior `v8` and `v6` deliverables are preserved under `paper/deliverables/archive/`.

## Key Technical Components
1. **Phase 1 (`results/phase1_v9`):** Fixes the weak-lookup GPS guide in `menu_hybrid{1,5,24}` and evaluates 4-panel particle filters alongside all `feedback_v8` controls.
2. **Phase 2 (`results/phase2_v9`, `src/imm_bayes_v9.py`, `src/ablation_train_v9.py`):** Replaces the hard `3 m/s` heading switch with a continuous logistic speed-gated two-mode adaptive circular heading filter (`AC-Bayes` / `imm_*` keys), source-only empirical+Toeplitz 256-beam kernel (`fit_beam_kernel`), lag-and-speed-aware Bayesian RF+GPS fusion with monotone submodular greedy selection (`0.160 ms/frame` CPU), closed-loop observable-outage Online CRC (`imm_bayes_crc_track`, feasible $\rho_0=20\db$ / $\alpha=0.15$ and saturated $\rho_0\in\{8,15\}\db$), a calibrated Static Split-Conformal baseline (`static_crc_track`), and a training-fold structural ablation (`ablation_train.csv`).
3. **External Baselines (`src/external_baselines_v9.py`):** Evaluates a rotation-invariant angle-relative CUDA GRU (`res_gru_rf_gps{1,5,24}`), an absolute-beam CUDA GRU (`gru_rf_gps{1,5,24}`), a 2-state circular EKF (`ekf_rf_gps{1,5,24}`), and a discounted UCB bandit (`ucb_bandit{1,5,24}`) on the exact same 46,720 train / 16,796 test windows, with 4,000-draw paired & Bonferroni ($m=12$) CIs (`external_paired.csv`).
4. **Phase 3 (`results/phase3_v9`, `src/sim_3gpp_v2v_v9.py`, `src/link_budget_v9.py`):** Range-calibrated link budgets + path-loss/shadowing sensitivity ($n\in\{2.0,2.5,3.0\}$, $\sigma_{\mathrm{sh}}=3.5\db$), 533-event panel handover recovery, and a zero-leakage 3GPP TR 37.885 split evaluation (16-drive tuning split `seed=202601` -> `sim_3gpp_choice.json`; 48-drive held-out test `seed=202699`, comparing both zero-3GPP-tuning `AC-Frozen` and split-tuned `AC-Bayes` across all lags $L\in\{1,5,24\}$ with filtered-heading turn-rate $\omega_t$).

## Verification

```sh
python -m pytest -q tests/test_phase3_v9.py tests/test_phase2_v9.py tests/test_phase1_v9.py tests/test_feedback_v8.py
```
