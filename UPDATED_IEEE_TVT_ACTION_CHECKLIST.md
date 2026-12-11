# Updated IEEE TVT Human-Author Action Checklist

**Repository Status:** Code, frozen confirmatory evidence (`f14_power_aware_f11`), 13-block / 13-fold LOBO statistical audit, submodular matroid-exchange proofs (Propositions 1–3), 48 Crossref-verified references, 6 tables, 6 figures, narrative reconciliation (`FINAL_SOURCE_OF_TRUTH.md`), and clean-checkout public CI are **complete**.  
**Do NOT train `F17`/`F18` or re-tune `F14` against the locked test set.**

---

## Step 1 — Confirm Authorship & Compliance Metadata
- [ ] Finalize paper title (focused strictly on **Story A**: power-aware 5-beam shortlist selection & cross-panel candidate-exclusion rescue in 60 GHz V2V communications).
- [ ] Confirm co-author list, author order, exact affiliations, and corresponding-author contact in `paper/TVT/author_template.tex`.
- [ ] Prepare the mandatory **IEEE TVT Rule 9 AI-Use Disclosure** in `\section*{Acknowledgment}` (stating clearly that all manuscript text was written by the human authors, while AI coding/analysis tools assisted with software engineering, statistical auditing, and figure/table generation).

## Step 2 — Write Human-Authored Scholarly Prose in `paper/TVT/author_template.tex`
Using [`FINAL_MANUSCRIPT_READINESS_REPORT.md`](FINAL_MANUSCRIPT_READINESS_REPORT.md) and [`paper/TVT/AUTHOR_EVIDENCE_BRIEF.md`](paper/TVT/AUTHOR_EVIDENCE_BRIEF.md):
- [ ] **Abstract & Keywords:** Report exact Locked Test macro endpoints (`19,631` windows / `13` unseen blocks across Scenarios 36–39): `f14` `84.11%` Within-3 dB (`+4.47 pp` vs causal GPS `79.64%`) and `2.884 dB` APL (`-1.573 dB` vs GPS `4.457 dB`), severe `>10 dB` outages reduced from `15.09%` to `9.80%`.
- [ ] **Sections I–II (Intro & Related Work):** Frame the exact-accuracy vs received-power paradox (`geometry` `51.37%` and GPU `f12` `37.46%` exact Top-5 losing by `>2.3 dB` APL to `f14` `19.94%` exact) and cite the 48 verified references without claiming first-ever multimodal fusion or cross-paper numerical superiority over `64`-beam random-split studies.
- [ ] **Sections III–V (System Model, Protocol & Theory):** Include Propositions 1–3 (1-rank Facility-Location submodularity, Bayes-inconsistency of exact posterior Top-$K$ on bimodal multi-panel channels, and exact 1-exchange discrete-derivative sandwich $G_c - L_k \le \Delta U_C \le G_c$ + superadditive 2-slot justification for tail eviction and $\lambda=1.5$), $T_c = 83.3~\mu\text{s}$ vs spatial beam dwell $\Delta t_{\text{beam}} \in [29.1, 174.5]\text{ ms}$, zero-overlap 4-split table, `const_rescue_1` S39 control, and `f05_rgb_beyond64` null camera control.
- [ ] **Sections VI–VIII (Results, Discussion & Conclusion):** Walk through `Tables I–VI` and `Figures 1–6`, explicitly retaining:
  1. The `df = 12` equal-block Student-$t$ qualification on `f14 vs f11` (`[-0.225, +0.027] dB`) alongside favorable block bootstrap (`[-0.224, -0.022] dB`), exact $2^{13}$ sign-flip (`p = 0.00586`), and `13/13` LOBO folds;
  2. The `147.39 ms` uncompiled `B=1` Python sklearn CPU latency (`> 20 ms` frame budget) vs `0.372 ms/win` at `B=512`;
  3. Clear separation of analytical `100 us/probe` spectral efficiency (`2.831 bps/Hz` at `10 dB`, `4.218 bps/Hz` at `15 dB`) and non-deployable hindsight `oracle_173action_ceiling_diag` (`95.00%`, `0.998 dB`) from measured closed-loop RF throughput; and
  4. Explicit external-validity boundary (`13` unseen blocks within DeepSense Scenarios 36–39, not unseen cities/fleets).

## Step 3 — Compile & Inspect IEEEtran PDF (Overleaf or TeX Live)
- [ ] Upload `paper/TVT/` (`author_template.tex`, `references.bib`, `tables/tab1..6.tex`, `figures/fig1..6.pdf`) to Overleaf or compile locally via `pdflatex` -> `bibtex` -> `pdflatex` -> `pdflatex`. *(Never submit the archived Story B `paper/TVT/manuscript.pdf`.)*
- [ ] Verify zero undefined citations/labels, zero overfull `\hbox` on wide `table*` environments (`tab1`, `tab2`, `tab6`), readable figure text at 100% print scale, and total length **$\le 14$ pages** (IEEE TVT Rule 6).

## Step 4 — Optional High-Impact Extensions (Only Using New External Data / Engineering Export)
- [ ] *(Optional Systems Engineering — No Retraining)* Export frozen `f14` tree arrays to compiled C++ / ONNX / `treelite` to benchmark `< 2 ms` single-frame (`B=1`) CPU inference without changing any predictions.
- [ ] *(Optional External Generalization)* Evaluate the frozen methodology on an independently collected multi-panel V2V campaign or hardware testbed before making broader cross-city deployment claims.
