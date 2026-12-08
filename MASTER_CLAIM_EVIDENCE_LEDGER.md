# Claim and evidence ledger

Source locations below apply to the pre-audit snapshot c343722. See the [line-level historical narrative index](results/statistical_audit/narrative_claim_index.csv) and [tracked path inventory](results/statistical_audit/tracked_inventory.csv). The index preserves quantitative passages for triage; extracted historical lines are not certified findings.

| Claim and source | Independent check and conditions | Disposition |
|---|---|---|
| Stage 299 transfer RGB−GPS exact +5.42 pp [−2.86,+9.98]; power success −19.85 [−26.30,−11.26]; alternative-only −25.28 [−30.64,−15.86]. Manuscript §5. | Validation logits and profiles; audit_model_validation.py and robustness.py. Equal scenario weighting, three seeds, 11 blocks. Exact interval crosses zero. | Conditional development estimates; alternative post hoc. |
| Primary pooled-minus-transfer effect −1.39 pp [−13.01,+8.49]. Manuscript §5. | stage299/contrasts.json and block_summary.csv; ratio of sums within each scenario. | Prespecified exploratory comparison, inconclusive. |
| Geometry 78.04%, full-codebook RGB 48.71%, GPS 68.56%. Manuscript §5. | model_validation_diagnostics.csv; positive mean loss is worse. S39 reverses geometry/RGB ordering. | Reproduced, conditional. |
| K20 severe misses 16.80%, exclusion 14.23 points, ranking 2.57 points, ratio 84.7%. Manuscript §5. | candidate_width_summary.csv, width=20, macro, visual, threshold=10; verifies nested sets. | Reproduced oracle diagnostic for this candidate generator. |
| Width 40 RGB vs GPS +0.011 pp; widening visual width +0.329 pp. Stage 267 report. | stage267/evidence.json. Different estimands. Both intervals include zero. | Conditional; README previously conflated these effects. |
| K20 constrained split contrast +0.717 pp, omitting S39 +0.040 pp. Stage 219 audit. | variation_v1/stage219/audit.json; robustness.py uses sequence totals for the S39 diagnostic. | Historical development result, checkpoint-selection sensitivity. |
| 30 fits, 12 epochs per fit. Methods §4. | 30 recorded checkpoint hashes, matching selected epochs and full histories in checkpoint_checks.csv. | Verified artifact provenance; accuracy retraining reproducibility not established. |
| 10 independent blocks, z-based p<1e−11, causal CE collapse, measured deployment gain. Historical README, FINAL_SUBMISSION_STATUS. | 11 observed keys, no randomization of sensors, no measured radio throughput. | Unsupported. |
| PAR-Net 81.10%, +2.54 pp, 4.32 dB; KM-ACC 76% sweep reduction. Historical ablation table. | unified_benchmark.py cosine at line 314 and hardcoded rows from line 360; AUDIT/PAR_NET_KMACC_VERIFICATION.md documents provenance. | Deprecated synthetic diagnostics. |
| 100 μs/probe, fixed frame, Doppler, 0.85 ms complete alignment cost. COMMUNICATION_COST_AUDIT.md. | Analytical sensitivity only, see PHYSICAL_LAYER_VALIDATION.md. | Hypothetical timing inputs. |
| Absolute firstness, improved performance on new routes, test performance, mounting calibration. | No independent drives or hardware confirmation. | Unestablished. |

The machine-readable data are under results/statistical_audit, results/swin_comparison_v1/stage299, results/variation_v1/stage219, and results/widecheck_v1/stage267. Historical phase plans, source metadata and EDA descriptions are not independent model-performance studies.
