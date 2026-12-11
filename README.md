# DeepSense-V2V Five-Beam Forecasting Benchmark (Scenarios 36–39)

This repository investigates out-of-distribution five-beam 60 GHz V2V shortlist forecasting across **DeepSense 6G Scenarios 36–39** under strict chronological block isolation (`54,604` train / `41` blocks; `16,643` validation / `11` blocks; `14,025` held-out calibration / `11` blocks; `19,631` locked test / `13` blocks).

## Authoritative Headline Results (Frozen & Verified)

| Method | Val Within-3 dB / APL | Held-Out Calib 3 dB / APL | Locked Test 3 dB / APL | Role |
|---|---:|---:|---:|---|
| `geometry_contiguous` | 78.04% / 5.017 dB | 84.41% / 3.375 dB | 72.94% / 5.189 dB | Analytic geometry baseline |
| `gps_shift9` | 84.80% / 4.597 dB | 89.16% / 2.905 dB | 79.64% / 4.457 dB | Within-$K_{64}$ learned GPS |
| `const_rescue_1` | 90.49% / 2.796 dB | 93.98% / 1.371 dB | 80.35% / 3.898 dB | Constant 1-beam control (fails omit-S39) |
| `beyond64_primary` | 87.62% / 2.667 dB | 92.43% / 1.647 dB | 81.36% / 3.081 dB | Prespecified beyond-$K_{64}$ policy |
| `f11_synthesis_hgb_panel_slot` | 90.11% / 2.086 dB | 93.83% / 1.433 dB | 83.37% / 3.049 dB | Binary 3 dB synthesis ablation |
| `f12_gpu_neural_setcover` | 81.80% / 3.567 dB | 87.53% / 2.278 dB | 73.84% / 5.532 dB | GPU `PanelMixNet` (`37.46%` Test Top-5 exact) |
| **`f14_power_aware_f11` (Champ.)** | **90.50% / 1.955 dB** | **93.94% / 1.390 dB** | **84.11% / 2.884 dB** | **Frozen power-aware champion** |
| `f15_power_anchors_multihorizon` | 90.56% / 1.950 dB | 93.94% / 1.399 dB | 83.74% / 2.966 dB | Pre-registered secondary variant |
| `oracle_173action_ceiling_diag` | 97.17% / 0.901 dB | 97.51% / 0.680 dB | 95.00% / 0.997 dB | Non-deployable hindsight ceiling |

### Key Verified Scientific Findings
1. **Candidate Exclusion Beats Reranking & Synchronized RGB:** Across `16,643` validation windows, `1,949 / 2,235` misses of `gps_shift9` lacked *any* within-3 dB beam inside $K_{64}$; causal 9-frame RGB (`f05_rgb_beyond64`, `87.00%`) tied training-permuted and eval-shuffled controls (`86.97%` / `86.91%`).
2. **Exact-Accuracy vs. Signal-Power Paradox:** On Locked Test, GPU `PanelMixNet` (`f12`) achieved `37.46%` Top-5 exact accuracy yet worsened APL (`5.532 dB`) and Within-3 dB (`73.84%`), whereas power-aware GPS-anchored substitution (`f14`) achieved `84.11%` Within-3 dB and `2.884 dB` APL (`-1.573 dB` vs GPS, 95% CI `[-1.875, -0.786]`; `-1.014 dB` vs `const_rescue_1`, CI `[-1.201, -0.683]`) with positive LOSO gains on every leave-one-scenario-out fold (`loso_gps_3db_min = +3.24 pp`, `loso_ctrl_3db_min = +1.31 pp`).
3. **Systems Utility, Latency & Physical Failure Modes:** On Locked Test ($\gamma_0 = 15\text{ dB}, T_f = 20\text{ ms}, t_p = 100~\mu\text{s}$), `f14` delivers **`4.218 bps/Hz`** analytical effective SE (`gps_shift9`: `3.985`, `f12`: `3.822`, $K=64$: `2.998`, $K=256$: `0.000`). Measured fold-36 single-seed `f14` (`24.48 MB`, GPS-only CPU) runs in **`0.372 ms/window`** batched (`B=512`), while unoptimized sequential sklearn dispatch takes `147.39 ms` at `B=1` (vs. `17.98 ms` for CPU `f12`), highlighting tree compilation for real-time edge inference. Scenario 38's harder `66.39%` rate reflects slow/close-range urban kinematics (`42.18%` cross-panel mismatch), cleanly stratified by `f14`'s causal exclusion probability (`0.72%` severe outage in Q1 vs. `38.23%` in Q4).
4. **Physical-Layer & Statistical Scope:** Small-scale Doppler coherence time at $60\text{ GHz}, 30\text{ m/s}$ is $T_c \approx c / (2 f_c v) = 83.3~\mu\text{s}$, distinct from geometric beam-alignment dwell. Block bootstrap intervals reflect `11` (`val`), `11` (`calib`), and `13` (`test`) recording blocks across four DeepSense driving scenarios; radio throughput and live closed-loop probing latency remain outside offline replay data.

---

## Navigation

### Authoritative Project & Locked Confirmatory Docs
- [Final Closeout Report](FINAL_CLOSEOUT_REPORT.md)
- [Locked Evaluation Protocol V1](paper/LOCKED_EVAL_PROTOCOL_V1.md) & [Locked Eval Report](results/locked_eval_v1/LOCKED_EVAL_REPORT.md)
- [Combined Val / Calib / Test CSV](results/locked_eval_v1/combined_val_calib_test.csv)
- [Final Decision Memo](paper/FINAL_DECISION_MEMO.md) & [Antigravity Research Tracker (Studies V2–V4)](paper/ANTIGRAVITY_TRACKER.md)
- [Claim & Evidence Ledger](MASTER_CLAIM_EVIDENCE_LEDGER.md)
- [IEEE TVT Human-Author Package](paper/TVT/author_template.tex), [Evidence Brief](paper/TVT/AUTHOR_EVIDENCE_BRIEF.md), [Verified BibTeX](paper/TVT/references.bib), [Figures](paper/TVT/figures), [Tables](paper/TVT/tables)

### Historical Studies, Audits & Superseded References
- Study Ledgers: [Study V2 (`f01..f10`)](results/study_v2/STUDY_V2_SUMMARY.md) · [Study V3 (`f11..f14`)](results/study_v3/STUDY_V3_SUMMARY.md) · [Study V4 (`f15..f16`, 2-miss stop)](results/study_v4/STUDY_V4_SUMMARY.md)
- Beyond-64 Audit & Controls: [Audit Summary](results/audit_beyond64_v1/README.md) · [Simple Controls](results/controls_v1/README.md)
- Forensic & Literature Audits: [Complete Forensic Audit](COMPLETE_FORENSIC_AUDIT.md) · [Novelty & Related Work Audit](NOVELTY_AND_RELATED_WORK_AUDIT.md) · [Data Isolation Audit](DATA_ISOLATION_AUDIT.md) · [TVT Pre-Submission Review](paper/TVT/PRE_SUBMISSION_REVIEW.md)
- Superseded Historical Reference Drafts (predate Studies V2–V4 & Locked Test): [Legacy Working TeX](paper/TVT/manuscript.tex) · [Legacy Markdown Manuscript](paper/V2V_BEAM_FORECASTING_MANUSCRIPT.md) · [Legacy Experiment Tracker](paper/EXPERIMENT_TRACKER.md)
