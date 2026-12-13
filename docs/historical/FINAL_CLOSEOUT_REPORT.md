> **[Current discussion manuscript](paper/deliverables/current/DeepSense-V2V.pdf)** · [Post hoc results and timing limitations](results/review_v3/README.md). This earlier record predates the GPS audit. References below to an active template concern human authoring only. The current manuscript uses PAE for F14.

# DeepSenseV2V — Final Closeout Report

**Date:** 2026-12-11  
**Workspace:** `D:\DeepSenseV2V` (`origin/master` remote: `https://github.com/moazzem-hossain-majumder/DeepSenseV2V`)  
**Confirmatory Champion:** `f14_power_aware_f11` (`results/study_v3/f14_power_aware_f11/`)

---

## 1. Executive Summary of Results (Val, Held-Out Calib, Locked Test)

All metrics are equal-weighted four-scenario macro means (Scenarios 36–39, 3 seeds `(218, 42, 7)` for `f11`–`f15`), produced with zero retraining on `calib` or `test` ([LOCKED_EVAL_PROTOCOL_V1.md](paper/LOCKED_EVAL_PROTOCOL_V1.md), [LOCKED_EVAL_REPORT.md](results/locked_eval_v1/LOCKED_EVAL_REPORT.md)).

| Method | Val 3 dB / APL | Calib 3 dB / APL | Locked Test 3 dB / APL | Test Sev >10 dB | Test Top-5 Exact |
|---|---:|---:|---:|---:|---:|
| `geometry_contiguous` | 78.04% / 5.017 dB | 84.41% / 3.375 dB | 72.94% / 5.189 dB | 18.68% | 51.37% |
| `gps_shift9` | 84.80% / 4.597 dB | 89.16% / 2.905 dB | 79.64% / 4.457 dB | 15.09% | 19.31% |
| `const_rescue_1` (control) | 90.49% / 2.796 dB | 93.98% / 1.371 dB | 80.35% / 3.898 dB | 13.54% | 20.16% |
| `beyond64_primary` | 87.62% / 2.667 dB | 92.43% / 1.647 dB | 81.36% / 3.081 dB | 10.33% | 19.41% |
| `f11_synthesis_hgb_panel_slot` | 90.11% / 2.086 dB | 93.83% / 1.433 dB | 83.37% / 3.049 dB | 10.39% | 19.94% |
| `f12_gpu_neural_setcover` | 81.80% / 3.567 dB | 87.53% / 2.278 dB | 73.84% / 5.532 dB | 19.19% | 37.46% |
| **`f14_power_aware_f11` (Champ.)** | **90.50% / 1.955 dB** | **93.94% / 1.390 dB** | **84.11% / 2.884 dB** | **9.80%** | **19.94%** |
| `f15_power_anchors_multihorizon` | 90.56% / 1.950 dB | 93.94% / 1.399 dB | 83.74% / 2.966 dB | 10.18% | 20.02% |
| `oracle_173action_ceiling_diag` (Diag.) | 97.17% / 0.901 dB | 97.51% / 0.680 dB | 95.00% / 0.997 dB | 1.81% | 24.37% |

### Confirmatory Takeaways on Locked Test (`19,631` windows / `13` blocks)
- **`f14` vs `gps_shift9`:** `+4.47 pp` within-3 dB (`[+2.18, +5.94]`), `-1.573 dB` APL (`[-1.875, -0.786]`), severe `>10 dB` outages reduced from `15.09%` to `9.80%`.
- **`f14` vs `const_rescue_1`:** `+3.76 pp` within-3 dB (`[+2.65, +5.11]`), `-1.014 dB` APL (`[-1.201, -0.683]`); `const_rescue_1` drops behind `beyond64` when Scenario 39 is excluded (`omit39_apl`: `f14 = 2.315 dB` vs `ctrl = 3.468 dB`).
- **`f14` vs `f11` (continuous power-aware objective ablation):** `-0.165 dB` APL (`[-0.224, -0.022]`), `+0.74 pp` within-1 dB (`[+0.10, +0.99]`).
- **Exact-Accuracy vs Power Paradox:** `f12` achieves `37.46%` Top-5 exact accuracy (highest learned exact hit rate) yet degrades to `73.84%` / `5.532 dB` APL, directly illustrating why exact-beam optimization misaligns with 5-beam communication link survival.
- **Systems Utility, Measured Latency & S38 Physical Failure Mode:** At $\gamma_0 = 15\text{ dB}, T_f = 20\text{ ms}$ ($100~\mu\text{s}$/probe), `f14` reaches **`4.218 bps/Hz`** effective SE (`gps_shift9`: `3.985`, `f12`: `3.822`, serial $K=64$: `2.998`, exhaustive $K=256$: `0.000`). Fold-36 single-seed `f14` (`24.48 MB`, GPS-only CPU) runs in **`0.372 ms/window`** batched (`B=512`), though sequential sklearn dispatch takes `147.39 ms` at `B=1` vs. `17.98 ms` for CPU `PanelMixNet`. Scenario 38's lower `66.39%` survival stems from slow/close-range maneuvering (`0.15 m/s`, `9.17 m` in severe outages; `42.18%` cross-panel mismatch overall), and `f14`'s causal $\hat{P}(\mathrm{excl}\mid x)$ stratifies S38 risk from `0.72%` severe outage (Q1) to `38.23%` (Q4).

---

## 2. Why Iterative Optimization Stopped

Optimization terminated cleanly under the prespecified Study V4 2-miss stopping criterion after `f15` (statistically tied on 3 dB/APL at `90.56% / 1.950 dB`) and `f16` (deeper boosting slight overfit at `89.89% / 2.045 dB`), automatically skipping `f17`. Locked-test results subsequently validated that decision: `f14` outperformed `f15` out of sample (`84.11% / 2.884 dB` vs `83.74% / 2.966 dB`).

---

## 3. Verified Artifact Inventory

- **Protocol & Decision Docs:** [paper/LOCKED_EVAL_PROTOCOL_V1.md](paper/LOCKED_EVAL_PROTOCOL_V1.md), [paper/FINAL_DECISION_MEMO.md](paper/FINAL_DECISION_MEMO.md), [paper/ANTIGRAVITY_TRACKER.md](paper/ANTIGRAVITY_TRACKER.md)
- **Locked Eval Data & Results:** [src/locked_eval_v1.py](src/locked_eval_v1.py), [results/locked_eval_v1/combined_val_calib_test.csv](results/locked_eval_v1/combined_val_calib_test.csv), [results/locked_eval_v1/LOCKED_EVAL_REPORT.md](results/locked_eval_v1/LOCKED_EVAL_REPORT.md), [results/locked_eval_v1/freeze.json](results/locked_eval_v1/freeze.json)
- **IEEE TVT Author Package:** [paper/TVT/author_template.tex](paper/TVT/author_template.tex), [paper/TVT/AUTHOR_EVIDENCE_BRIEF.md](paper/TVT/AUTHOR_EVIDENCE_BRIEF.md), [paper/TVT/references.bib](paper/TVT/references.bib) (48 verified references), [paper/TVT/REFERENCES_VERIFIED.md](paper/TVT/REFERENCES_VERIFIED.md), [paper/TVT/figures/](paper/TVT/figures), [paper/TVT/tables/](paper/TVT/tables), [src/generate_paper_assets.py](src/generate_paper_assets.py), [src/build_verified_bib.py](src/build_verified_bib.py)
- **Historical & Audit Ledgers:** [README.md](README.md), [MASTER_CLAIM_EVIDENCE_LEDGER.md](MASTER_CLAIM_EVIDENCE_LEDGER.md), [results/study_v2/STUDY_V2_SUMMARY.md](results/study_v2/STUDY_V2_SUMMARY.md), [results/study_v3/STUDY_V3_SUMMARY.md](results/study_v3/STUDY_V3_SUMMARY.md), [results/study_v4/STUDY_V4_SUMMARY.md](results/study_v4/STUDY_V4_SUMMARY.md)
- **Verification Suite (all 8 unittest modules):** `test_beyond64`, `test_trajectory_v1`, `test_selective_rgb`, `test_study_v2`, `test_study_v3`, `test_study_v4` (`f17` cleanly skipped), `test_locked_eval_v1`, `test_paper_assets`.

---

## 4. Remaining Human-Author Deliverables (IEEE TVT Rules 6 & 9)

1. Confirm manuscript title, author list/order, affiliations, corresponding email, and co-author approvals.
2. Independently draft prose in [paper/TVT/author_template.tex](paper/TVT/author_template.tex) grounded in [AUTHOR_EVIDENCE_BRIEF.md](paper/TVT/AUTHOR_EVIDENCE_BRIEF.md) (do not submit historical AI-drafted [manuscript.tex](paper/TVT/manuscript.tex) prose).
3. Disclose AI assistance for code, analysis, and figure generation accurately in the Acknowledgment.
4. Compile `paper/TVT/author_template.tex` in Overleaf or TeX Live (`pdflatex` + `bibtex` + 2x `pdflatex`, not installed locally on this Windows host) and verify `<= 14` IEEEtran pages.
