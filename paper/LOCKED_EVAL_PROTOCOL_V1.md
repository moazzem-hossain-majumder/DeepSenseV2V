# Locked One-Shot Confirmatory Evaluation Protocol (V1)

**Date Frozen:** 2026-12-11 (prior to any read of `calib` or `test` target powers)  
**Pre-Test Snapshot Commit:** `1ad2b58` on `origin/master`  
**Owner Authorization:** Explicitly authorized on 2026-12-11 ("complete step 1 to 4 one by one and push to github").

---

## 1. Non-Negotiable Isolation & Zero-Retraining Rules

1. **Zero retraining, zero tuning, zero second peeks:** No model weights, anchors, thresholds, offsets, hyperparameters, or architecture choices may be modified, refitted, or tuned on `calib` or `test`. Every fold checkpoint is frozen on development training shards only and SHA-256 verified against its existing `fold{s}.json` / `freeze.json` manifest before loading.
2. **Calibration split role (`calib`):** Evaluated once strictly as an independent held-out replication split (`14,025` windows across `11` unseen recording blocks) without recalibrating thresholds or selecting models.
3. **Locked Test split role (`test`):** Evaluated once strictly as the one-shot confirmatory generalization split (`19,631` windows across `13` unseen recording blocks). All confirmatory outcomes — positive, neutral, or negative — must be reported honestly.
4. **Strict cross-split identity verification:** Before exporting `calib` or `test` shards to `data/processed/locked_eval_v1/`, `src/locked_eval_v1.py` verifies `data/processed/publication_v1/receipt.json` SHA-256 digests (`manifest.jsonl`, `arrays.npz`, and all four raw scenario CSVs) and asserts zero overlap in `block_key`, `seq_index`, or raw sample row indices (`x_indices ∪ {y_index}`) across `train`, `val`, `calib`, and `test`.

---

## 2. Partition Scope (`data/processed/publication_v1/manifest.jsonl`)

| Scenario | Dev Train (`windows / blocks`) | Dev Val (`windows / blocks`) | Held-Out `calib` (`windows / blocks`) | Locked `test` (`windows / blocks`) |
|---:|---:|---:|---:|---:|
| 36 | 8,789 / 10 | 5,236 / 3 | 3,179 / 3 | 5,983 / 3 |
| 37 | 17,017 / 10 | 4,862 / 3 | 2,805 / 3 | 4,300 / 3 |
| 38 | 21,318 / 13 | 3,366 / 3 | 3,179 / 3 | 5,796 / 4 |
| 39 | 7,480 / 8 | 3,179 / 2 | 4,862 / 2 | 3,552 / 3 |
| **Total** | **54,604 / 41** | **16,643 / 11** | **14,025 / 11** | **19,631 / 13** |

*Sequence-length note:* All sequences in `train`, `val`, and `calib` have length `187` windows; in `test`, the final sequence of each scenario (`seq_index` 137, 172, 199, 113) has length `186` windows. Therefore, causal lookback indexing (`k=9` 1.6s history, `k=13` 2.4s multi-horizon history, rolling std, and S38 9-frame visual descriptors) uses explicit `seq_index` boundaries (`histories_by_seq`, `causal_multihorizon_by_seq`, `visual_s38_by_seq`), verified to be bit-identical to modulo-187 indexing on `val`.

---

## 3. Pre-Registered Frozen Model Ladder

All models produce exact **five distinct codebook beam indices** in `{0..255}` per window, evaluated against the full 256-beam received power profile (`dBm`-scaled `10 * log10(max(pwr, 1e-12))`) at nominal `t+5` (`~0.5 s` ahead). Warm-up windows (`pos_in_seq < 8`) in all substitution policies fall back to `gps_shift9` (`context_ablation_v1['speeds']`).

| ID | Method | Checkpoint / Source | Role | Seeds |
|---:|---|---|---|---|
| 1 | `geometry_contiguous` | Analytic `order[:, :5]` via frozen `fold{s}.json` offset | Non-learned physical baseline | Deterministic |
| 2 | `gps_shift9` | `context_ablation_v1/fold{s}.joblib` (`speeds`) + `trajectory_v1/fold{s}_9.joblib` (`shift`) | Learned GPS-within-K64 baseline | Deterministic (218) |
| 3 | `const_rescue_1` | `controls_v1/fold{s}.json` (`const_rescue_1` beam+slot) | Non-contextual constant-beam control | Deterministic |
| 4 | `beyond64_primary` | `beyond64_v1/fold{s}.joblib` (`primary` policy) | Original prespecified beyond-K64 baseline | Deterministic (218) |
| 5 | `f11_synthesis_hgb_panel_slot` | `study_v3/f11_synthesis_hgb_panel_slot/fold{s}.joblib` | Binary 3 dB ablation (same candidate generator, no continuous dB objective) | 218, 42, 7 |
| 6 | `f12_gpu_neural_setcover` | `study_v3/f12_gpu_neural_setcover/fold{s}.pt` + frozen S38 EfficientNet-B3 `features[:7]` | GPU `PanelMixNet` (exact-accuracy vs. power-loss paradox contrast) | 218, 42, 7 |
| 7 | **`f14_power_aware_f11`** | `study_v3/f14_power_aware_f11/fold{s}.joblib` + `f11` binary components | **PRIMARY CONFIRMATORY CHAMPION** | 218, 42, 7 |
| 8 | `f15_power_anchors_multihorizon` | `study_v4/f15_power_anchors_multihorizon/fold{s}.joblib` | Pre-registered secondary near-peak variant | 218, 42, 7 |
| 9 | `oracle_173action_ceiling_diag` | Hindsight best of `{gps_base} ∪ f11_173_actions` using true target profiles | Non-deployable candidate-set ceiling diagnostic | Deterministic |

---

## 4. Pre-Registered Confirmatory Endpoints & Uncertainty Rule

- **Aggregation unit:** Equal-weighted **4-scenario macro mean** across Scenarios 36, 37, 38, and 39, averaged across the 3 frozen seeds `(218, 42, 7)` for stochastic families.
- **Primary confirmatory endpoints (`f14_power_aware_f11`):**
  1. 4-scenario macro **Average Power Loss (APL, dB)** and paired delta vs `gps_shift9` and vs `const_rescue_1`.
  2. 4-scenario macro **Within-3 dB Link Survival (%)** and paired delta vs `gps_shift9` and vs `const_rescue_1`.
- **Secondary endpoints:**
  - Within-1 dB near-peak success (%), Severe `>10 dB` outage rate (%), Top-1 and Top-5 exact beam accuracy (%).
  - Ablation delta: `f14` vs `f11` (isolating continuous capped-15 dB power-aware scoring).
  - Paradox contrast: `f12` vs `f14` on Top-5 exact accuracy vs APL / Within-3 dB.
  - Leave-one-scenario-out sensitivity (`omit-36..39`, especially `omit-39` APL and 3 dB vs `gps_shift9` and `const_rescue_1`).
  - Candidate exclusion & rescue accounting (`excluded` in K64, `rescued`, `gains`, `losses`, `fallback_pct`, `one`/`two` replacements) and per-block summaries.
- **Paired Block Bootstrap:** `4,000` within-scenario paired block resamples, `seed = 218`, resampling intact recording blocks within each scenario (`11` blocks in `calib`, `13` blocks in `test`), averaging across the 3 seeds per draw before computing 2.5th and 97.5th percentiles. Intervals explicitly reflect the small block count per scenario (2–4 blocks) and must be interpreted carefully.

---

## 5. Mandatory Pre-Flight `val` Gate

Before `calib` or `test` shards are exported or evaluated, `src/locked_eval_v1.py` **must** run the exact sequence-aware inference pipeline on `data/processed/isolated_v1/val_{36..39}.npz` and verify:
- Exact array identity (`np.array_equal`) against archived validation picks (`results/**/choices*.npz`) for `context_ablation_v1['speeds']`, `gps_shift9`, `const_rescue_1`, `beyond64_primary`, `f11` (all 3 seeds), `f14` (all 3 seeds), and `f15` (all 3 seeds).
- EfficientNet-B3 S38 spatial feature extraction matches `data/processed/swin_comparison_v1/s38.npy` (`atol=2e-2` in fp16) and causal 9-frame descriptors match `rgb_cache["val"][38]` (`atol=1e-4`).
- `f12` CUDA GPU inference reproduces saved `val` `choices{s}_seed{sd}.npz` within `>= 99.9%` exact row identity and `<= 0.02 pp` 3 dB / `<= 0.01 dB` APL (accounting only for minor GPU bf16 reduction order).
