# Final Antigravity Scientific, Reproducibility & IEEE TVT Audit

**Repository:** `https://github.com/moazzem-hossain-majumder/DeepSenseV2V` (`master`)  
**Target Venue:** IEEE Transactions on Vehicular Technology (TVT)  
**Confirmatory Champion:** `f14_power_aware_f11` (`84.11%` Within-3 dB, `2.8843 dB` APL, `9.80%` Severe >10 dB on locked test; untouched & SHA-256 verified)

---

## 1. Executive Scorecard (Independent Critical Assessment)

| Dimension | Score | Verdict & Rationale |
|---|---:|---|
| **Project Engineering & Reproducibility** | **9.2 / 10** | Public clean-checkout CI is 100% green (`133 passed, 0 failed`), SHA-256 receipts pass cross-OS via `.gitattributes`, zero split leakage (`0/0/0/0`), and README/audit docs are synchronized to `combined_val_calib_test.csv`. |
| **Scientific & Experimental Evidence** | **7.8 / 10** | Confirmed one-shot locked test (`19,631` windows / `13` blocks), verified 13-fold LOBO stability, exact $2^{13}$ permutation support vs `gps`/`ctrl`/`f11`, honest prior-art boundaries, and PHY timing corrections. Limited by single-dataset scope (`4` scenarios / `13` test blocks) and unoptimized `B=1` CPU dispatch (`147.39 ms`). |
| **Current Manuscript Prose Readiness** | **4.0 / 10** | All 6 tables (`tab1`–`tab6`), 6 figures (`fig1`–`fig6`), 38 Crossref-verified bibliography entries (`references.bib`), and `TVT_SUBMISSION_CHECKLIST.md` are submission-grade; however, `paper/TVT/author_template.tex` intentionally keeps prose blank for independent human authoring per IEEE TVT ethics. |
| **Editorial Recommendation** | **Major Revision (Submission Blocker: Human Prose + External Validation Scope)** | Ready for the human authors to write `author_template.tex` cleanly from `AUTHOR_EVIDENCE_BRIEF.md` and `TVT_SUBMISSION_CHECKLIST.md`. No further architecture tuning on DeepSense Scenarios 36–39 is warranted. |

---

## 2. Public CI & Reproducibility Resolution

- **Prior Failure Diagnosed:** GitHub Actions run (`117 passed, 13 failed, 19 skipped`) failed because tests under `tests/test_study_v2.py`, `tests/test_study_v3.py`, `tests/test_study_v4.py`, `tests/test_locked_eval_v1.py`, and related suites lacked clean-checkout `local_data` guards, and Windows-generated CRLF digests in `results/locked_eval_v1/freeze.json` conflicted with default LF git checkouts.
- **Root-Cause Fixes Implemented (Commits 2 & 4):**
  1. Added `pytest.ini` (`unit`, `synthetic`, `public_evidence`, `local_data`, `cuda`) and `.github/workflows/ci.yml` running `pytest -q -m "not local_data and not cuda" tests`, `paper/rebuild_evidence.py`, and `TestPublicLockedEvidenceHashes`.
  2. Added pure synthetic + hash verification tests in `tests/test_f14_synthetic.py` (`f14_db_targets`, `f11_build_action_sets`, `decode_f14`, causal window checks, cross-split leakage guard, SHA-256 tamper detection, `beyond64`, `freeze.json` parity).
  3. Added explicit `@pytest.mark.local_data` + `unittest.skipUnless(...)` guards for tests requiring untracked `.npz`/`.joblib`/`.pt` files.
  4. Added `.gitattributes` preserving exact byte digests across Linux and Windows checkouts (`results/mechanism_v1/reference/** -text`, `results/locked_eval_v1/*.csv text eol=crlf`).

---

## 3. Verification Summary (Exact Commands & Post-Edit Counts)

All checks below executed directly on disk after final edits:

1. **Clean Git-Checkout CI Marker Suite (Fresh `git clone --local` Sandbox, Zero Private Data/Checkpoints):**
   - Command: `python -m pytest -q -m "not local_data and not cuda" tests`
   - Result: **`133 passed, 22 deselected, 27 subtests passed` in `38.79s`** (`exit 0`, **0 failures**).
2. **Clean Git-Checkout Bare Pytest (Simulated Contributor Clean Clone):**
   - Command: `python -m pytest -q tests`
   - Result: **`133 passed, 22 skipped, 27 subtests passed` in `36.41s`** (`exit 0`, **0 failures**).
3. **Public Evidence Reconstruction (Isolated Output Directory):**
   - Command: `python paper/rebuild_evidence.py <temp>/rebuild_out`
   - Result: **`exit 0`** (reproduced all 20 full-codebook contrasts and 95% block intervals cleanly).
4. **Full Local CPU Integration Suite (`D:\DeepSenseV2V` with Local Shards & Frozen Models):**
   - Command: `python -m pytest -q -m "not cuda" tests`
   - Result: **`154 passed, 1 skipped, 27 subtests passed` in `49.37s`** (`exit 0`, **0 failures**).
   - Exact skip observed via `-rs`: `SKIPPED [1] tests/test_study_v4.py:77: Requires F17` (Study V4 stopped cleanly after F15 + F16 under the 2-miss stopping rule).
5. **Read-Only Statistical & LOBO Audit Execution:**
   - Command: `python -m src.final_statistical_audit`
   - Result: **`exit 0`**; verified `< 1e-6` exact parity between recomputed `choices_{calib,test}_{36..39}.npz` + `data/processed/locked_eval_v1/{calib,test}_{36..39}.npz` and `results/locked_eval_v1/combined_val_calib_test.csv`.
6. **Locked Evaluation Immutability Check:**
   - Command: `git diff --stat HEAD -- results/locked_eval_v1/`
   - Result: Empty (zero modifications to frozen confirmatory outputs or SHA-256 manifests).

---

## 4. Statistical, Baseline, F14 & PHY Audit Findings

- **Split Identity (`results/final_audit/split_identity_verification.csv`):** Verified `0` overlap in recording blocks, sequences, raw input rows, and target rows across `train` (`54,604 / 41 blk`), `val` (`16,643 / 11 blk`), `calib` (`14,025 / 11 blk`), and `test` (`19,631 / 13 blk`).
- **Per-Block & 13-Fold LOBO Sensitivity (`results/final_audit/`, `paper/TVT/tables/tab6_per_block_lobo.tex`):**
  - Replaced single-seed `test_blocks.csv` reporting with exact 3-seed unweighted block means across all 13 test blocks.
  - Across all **13 Leave-One-Block-Out folds**: `f14 − gps` maintains `ΔWithin-3 dB ∈ [+3.30, +5.16] pp` and `ΔAPL ∈ [-1.7363, -1.0948] dB`; `f14 − const_rescue_1` maintains `ΔAPL ∈ [-1.0799, -0.8359] dB`.
  - **Confidence Interval Transparency (`ci_sensitivity_audit.csv`):** Against `gps_shift9` and `const_rescue_1`, stratified block bootstrap (`B=4000`), equal-block Student-$t$ (`df=12`), exact $2^{13} = 8{,}192$ block sign-flip permutation (`p = 0.00391` and `p = 0.00879`), and 13-fold LOBO all exclude zero. Against `f11`, bootstrap/sign-flip (`p = 0.00586`)/LOBO (`[-0.2006, -0.0404] dB`) exclude zero while equal-block Student-$t$ (`df=12`) crosses zero (`[-0.2247, +0.0274] dB`) because `S39 Block 12` drives the largest continuous gain.
- **Prior-Art Positioning (`AUDIT/PRIOR_ART_AND_NOVELTY_MATRIX.md`):** Distinguishes `64`-beam random-split baselines (e.g., Mollah et al., GLOBECOM 2025) and LiDAR-based CLBP (Gao et al., TMC 2026) from matched 256-beam block-isolated comparators (`geometry_contiguous`, `gps_shift9`, `const_rescue_1`, `beyond64_primary`, `f12_gpu_neural_setcover`, `f11`, `f15`).
- **F14 Power-Aware Validation (`AUDIT/F14_POWER_AWARE_VALIDATION.md`):** Confirms `f14` (`995.3 / 3,193` rescues vs `120.0` losses, `74.91%` GPS fallback, strong `omit39` APL `2.3152 dB` vs GPS `3.5947 dB`), alongside hard `S38 Block 22` (`45.30%` Within-3 dB, `7.98 dB` APL).
- **Physical-Layer & Deployment Audit (`AUDIT/PHYSICAL_LAYER_DEPLOYMENT_AUDIT.md`):** Clearly separates small-scale Doppler coherence $T_c = 83.3\ \mu\text{s}$ ($60\text{ GHz}, 30\text{ m/s}$), spatial beam dwell ($29.1\text{--}174.5\text{ ms}$), analytical IEEE 802.11ad/ay `100 us/probe` SE proxies (`2.831 bps/Hz` at `10 dB`), and measured CPU latency (`B=1: 147.39 ms` vs `B=512: 0.372 ms/win`).

---

## 5. Exact Files Changed Across Overhaul Commits (1–4)

- **Commit 1 (`507cbef` — Forensic Audit):** `AUDIT/FINAL_REPOSITORY_AUDIT.md`
- **Commit 2 (`ecf2424` — CI & Synthetic Tests):** `.gitattributes`, `.github/workflows/ci.yml`, `pytest.ini`, `src/study_v4_common.py`, `tests/test_f14_synthetic.py`, and marker/guard updates across `tests/test_*.py` (`study_v2/v3/v4`, `locked_eval_v1`, `paper_assets`, `beyond64`, `trajectory_v1`, `selective_rgb`, `adaptive_width`, `confidence_v1`, `context_ablation`, `context_v1`, `coverage_v1`, `temporal_rgb`)
- **Commit 3 (`e203f53` — Phases 3–6 Audits):** `src/final_statistical_audit.py`, `results/final_audit/*` (7 CSVs + `STATISTICAL_AUDIT_REPORT.md`), `paper/TVT/tables/tab6_per_block_lobo.tex`, `AUDIT/PRIOR_ART_AND_NOVELTY_MATRIX.md`, `AUDIT/F14_POWER_AWARE_VALIDATION.md`, `AUDIT/PHYSICAL_LAYER_DEPLOYMENT_AUDIT.md`
- **Commit 4 (Phases 7–9 — Checklist, README, Parity, Audit):** `.gitattributes`, `paper/TVT/TVT_SUBMISSION_CHECKLIST.md`, `paper/TVT/author_template.tex`, `tests/test_paper_assets.py`, `README.md`, `FINAL_ANTIGRAVITY_AUDIT.md`

*(Pre-existing untracked/modified supervisor heartbeats under `results/data_acquisition/*_supervisor.json` and `results/swin_comparison_v1/stage299/progress_monitor_heartbeat.txt` were intentionally untouched.)*

---

## 6. Remaining Human-Author Tasks & Scientific Weaknesses

1. **Human Authoring of `paper/TVT/author_template.tex`:** Draft Title, Abstract, Introduction, Related Work, System Model, Protocol, Method, Results, Discussion, and Conclusion directly from `paper/TVT/AUTHOR_EVIDENCE_BRIEF.md` and `paper/TVT/TVT_SUBMISSION_CHECKLIST.md`, then compile PDF via IEEEtran.
2. **External Dataset Replication (Future Work):** `test` covers `13` unseen recording blocks within DeepSense Scenarios 36–39; independent external routes/cities remain untested.
3. **Edge Inference & Over-the-Air RF Validation (Future Work):** Distill/compile `f14` to C++/ONNX for `< 20 ms` single-frame (`B=1`) execution and measure real closed-loop 60 GHz probing overhead over hardware.
