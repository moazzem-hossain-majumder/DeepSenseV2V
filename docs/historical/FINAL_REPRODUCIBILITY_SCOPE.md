# Final Reproducibility Scope & Verification Boundaries

**Status:** Canonical Engineering & Reproducibility Scope (`master`)  

To prevent overclaiming what public GitHub Actions CI verifies when raw DeepSense 6G sensor datasets (`data/raw/scenario36..39`, tens of GB of RGB/power sweeps) and processed shards (`data/processed/`) cannot be redistributed in Git, this repository enforces a strict **three-tier reproducibility taxonomy**:

---

## 1. What Each Reproducibility Tier Actually Proves

| Tier | Environment & Inputs Required | Exact Command(s) | What It **DOES** Prove | What It **DOES NOT** Prove |
|---|---|---|---|---|
| **Tier A: Public Clean-Checkout CI** *(Runs on every GitHub push / PR)* | Fresh `git clone` + `pip install -r requirements-ci.txt` (**zero** private `.npz` shards, **zero** `.joblib`/`.pt` checkpoints, CPU only) | `python -m pytest -q -m "not local_data and not cuda" tests` and `python paper/rebuild_evidence.py /tmp/out` | 1. Mathematical correctness of `f14_db_targets`, `f11_build_action_sets`, `decode_f14`, 5-unique-beam constraints, causal sequence warm-up, cross-split leakage detector, and Propositions 1–3 submodular bounds on **synthetic fixtures** (`tests/test_f14_synthetic.py`).<br>2. Byte-level **tamper-detection** of tracked `results/locked_eval_v1/*.csv` against `freeze.json` SHA-256 digests.<br>3. Exact numerical parity between tracked CSVs, `results/final_audit/*.csv`, LaTeX `tab1..6.tex`, `fig1..6.{pdf,png}`, and 48 BibTeX entries (`tests/test_paper_assets.py`).<br>4. Deterministic summary reconstruction of tracked Stage 299 / paired-geometry records (`paper/rebuild_evidence.py`). | **Does NOT** re-run model training from raw data, **does NOT** execute frozen `.joblib`/`.pt` checkpoints on `19,631` test windows, and **must NEVER** be described as an independent from-scratch reproduction of locked evaluation. |
| **Tier B: Local Frozen-Artifact & Split-Identity Replay** *(Verified locally on workstation)* | Local checkout + `data/processed/{publication_v1,isolated_v1,locked_eval_v1}/` + frozen `results/study_v{2,3,4}/*/*.{joblib,pt}` | `python -m pytest -q -m "not cuda" tests` and `python -m src.final_statistical_audit` | 1. Zero block, sequence, input-row, and target-row overlap across all `104,903` windows (`54,604` train / `16,643` val / `14,025` calib / `19,631` test).<br>2. SHA-256 integrity of every frozen `.joblib` and `.pt` checkpoint registered prior to locked evaluation.<br>3. Exact `< 10^{-6}` recomputation of all 9 methods, all 3 seeds (`218, 42, 7`), all 13 test blocks, 13-fold LOBO, `df=12` Student-$t$, and $2^{13}$ sign-flip permutations directly from `choices_{calib,test}_{36..39}.npz` and `profiles`. | **Does NOT** retrain models from raw CSV/JPG sensor folders (`data/raw/`) unless full training scripts are invoked. |
| **Tier C: Full From-Scratch Raw-Data Pipeline** | Official DeepSense 6G Scenarios 36–39 downloaded from `deepsense6g.net` into `data/raw/scenario{36..39}/` + Python 3.11 + CUDA GPU (for `f12` / EfficientNet caching) | `src/publication_data.py` -> `src/study_v2_families.py` -> `src/study_v3_f11.py` -> `src/study_v3_f12_gpu.py` -> `src/study_v3_f14_power.py` -> `src/study_v4_f15.py` -> `src/locked_eval_v1.py` | Independent end-to-end regeneration of isolated partitions, model training, inner 2-scenario cross-fitting, and locked evaluation. | Subject to minor hardware/CUDA floating-point non-determinism on GPU neural baseline `f12` unless exact CPU/CUDA/sklearn versions (`hardware_env.json`) match. |

---

## 2. Pytest Marker Architecture (`pytest.ini`)

- `@pytest.mark.unit` / `@pytest.mark.synthetic`: Pure mathematical and synthetic-array verification (runs in Tier A public CI).
- `@pytest.mark.public_evidence`: Verifies tracked CSVs, LaTeX tables, figures, BibTeX catalog, and SHA-256 tamper receipts (runs in Tier A public CI).
- `@pytest.mark.local_data`: Requires local `data/processed/` `.npz` shards and/or frozen `.joblib`/`.pt` checkpoints (deselected in Tier A CI via `-m "not local_data and not cuda"`, cleanly skipped under bare `pytest` on a clean clone, and **executed** in Tier B local runs).
- `@pytest.mark.cuda`: GPU training/checkpoint smoke tests requiring a local CUDA device.
