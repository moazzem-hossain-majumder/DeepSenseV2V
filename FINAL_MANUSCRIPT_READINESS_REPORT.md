> **[Current discussion manuscript](paper/deliverables/current/DeepSense-V2V.pdf)** · [Post hoc results and timing limitations](results/review_v3/README.md). This earlier record predates the GPS audit. References below to an active template concern human authoring only. The current manuscript uses PAE for F14.

# Final IEEE TVT Manuscript Readiness Report & Author Blueprint

**Target Venue:** *IEEE Transactions on Vehicular Technology (TVT)* — Regular Paper (`IEEEtran`, `10pt,journal,letterpaper`, $\le 14$ pages initial submission)  
**Active LaTeX Source:** [`paper/TVT/author_template.tex`](paper/TVT/author_template.tex)  
**Important Ethical Boundary (IEEE TVT Rule 9):** All scholarly prose in `author_template.tex` remains intentionally unwritten so the human authors write every paragraph independently from verified evidence. **Note:** `paper/TVT/manuscript.pdf` is an archived build of the retired Story B draft (`manuscript.tex`), **not** a build of `author_template.tex` (see [`paper/TVT/README.md`](paper/TVT/README.md)).

---

## 1. Complete Section-by-Section Writing Outline & Evidence Map

| Section in `author_template.tex` | Target Length | Required Scientific Content | Linked Tables / Figures | Authoritative Data & Citation Keys |
|---|---:|---|---|---|
| **Title, Byline, Abstract & Index Terms** | 0.5 pg | State the 5-beam `+500 ms` forecasting problem on 256-beam ($4\times 64$) 60 GHz V2V links (DeepSense Scenarios 36–39), the exact-accuracy vs received-power inversion, the factorized submodular 1-exchange regret-rescue method (`f14`), and locked-test results (`84.11%` Within-3 dB, `2.884 dB` APL vs `79.64%` / `4.457 dB` causal GPS across `19,631` windows in `13` blocks). | — | `combined_val_calib_test.csv` |
| **I. Introduction** | 1.5 pg | Motivate 60 GHz V2V probing overhead (`256` beams $\times 100~\mu\text{s} = 25.6\text{ ms} > 20\text{ ms}$ frame vs `5` probes $= 0.5\text{ ms}$); explain $4\times 64$ multi-panel candidate exclusion under mobility/blockage; summarize the 4 contributions (submodular exchange formulation + Prop. 2 Top-$K$ inconsistency proof; empirical accuracy-vs-power paradox & null RGB rescue; zero-overlap 4-split + S39 trap control + 13-fold LOBO protocol; open-source benchmark with honest latency/RF boundaries). | — | `choi2016mmwave`, `va2016beamwidth`, `giordani2018tutorial`, `alkhateeb2023deepsense`, `morais2025v2v`, `deepsense2023challenge` |
| **II. Related Work** | 1.5 pg | Synthesize 4 themes across all **48 verified references**: (1) mmWave tracking & spatial coherence; (2) GPS/kinematic V2X alignment; (3) vision/LiDAR/world-model/generative V2V fusion (explaining why 64-beam random-split results like `mollah2025globecom` and LiDAR `gao2026clbp` are non-comparable); (4) multi-panel arrays, shortlist probing, power-informed ranking, and conformal risk calibration. | — | All 48 keys in `REFERENCES_VERIFIED.md` (`fabiani2024asilomar`, `mollah2025globecom`, `charan2025multicandidate`, `liu2026beamworld`, `peng2026cmgf`, `terui2024multipanel`, `ibanez2026geometry`, `wang2026pimrc`, `heng2022sitespecific`, `yoo2026conformal`, `zecchin2025wcrc`, etc.) |
| **III. System Model & Physical-Layer Timing** | 1.25 pg | Define $4\times 64$ codebook $\mathcal{B}=\{0,\dots,255\}$, causal 5-step GPS input $x_t$ at offsets $\{-8,-6,-4,-2,0\}$, target power profile $P_{t+5} \in \mathbb{R}^{256}$ (`+500 ms`), shortlist $S \subset \mathcal{B}$ ($|S|=5$), best-of-5 deficit $\Delta(S;P)$, and clearly separate $T_c = 83.3~\mu\text{s}$ carrier phase coherence from directional spatial beam dwell $\Delta t_{\text{beam}} \in [29.1, 174.5]\text{ ms}$ and analytical probing overhead. | — | `AUDIT/PHYSICAL_LAYER_DEPLOYMENT_AUDIT.md`, `va2016beamwidth`, `giordani2018tutorial` |
| **IV. Dataset Partitions & Statistical Protocol** | 1.0 pg | Detail zero-overlap block/sequence/raw-row separation (`train 54,604/41`, `val 16,643/11`, `calib 14,025/11`, `test 19,631/13`); inner 2-scenario cross-fitting; protocol-listed SHA-256 checkpoint freeze; equal-scenario macro averaging across 3 seeds (`218, 42, 7`); and 5-way CI sensitivity (`B=4000` stratified block bootstrap, `df=12` Student-$t$, exact $2^{13}$ sign-flip, micro average, 13-fold LOBO). | — | `split_identity_verification.csv`, `LOCKED_EVAL_PROTOCOL_V1.md`, `STATISTICAL_AUDIT_REPORT.md` |
| **V. Submodular Power-Regret Theory, Controls & Factorized Rescue (`F14`)** | 2.25 pg | State **Propositions 1–3**; explain $K_{64}$ exclusion (`3,193/19,631` test windows); specify the 173-action modification space (`160` single swaps + `13` tail-evicted cross-panel pairs), fold-specific capped-power weights and gate types per [audit](paper/POWER_GAP_AUDIT.md), `const_rescue_1` S39 `{32,33}` control, `f05_rgb_beyond64` null camera control, `f12` GPU `PanelMixNet`, and Study V4 2-miss stop rule. | `tab3`, `tab4` | `AUDIT/F14_POWER_AWARE_VALIDATION.md`, `src/study_v3_f14_power.py`, `src/study_v3_f11.py` |
| **VI. Experimental Results** | 3.5 pg | Lead with F14 against trajectory GPS and the constant control. Show exact-hit tradeoffs, gain and loss counts and F11 weighting sensitivity. Separate initial development controls, adapted baselines and the guarded extension. Include the post-hoc gain threshold alone. | Tables I–IX, Figures 1–6 | [Author evidence](paper/TVT/AUTHOR_EVIDENCE_BRIEF.md) |
| **VII. Discussion & Limitations** | 1.0 pg | Discuss validation reuse vs locked test; finite 13-block statistical support; absence of external city/fleet replication; `147.39 ms` uncompiled `B=1` Python sklearn dispatch vs `<20 ms` C++/ONNX target; offline logged powers vs unmeasured closed-loop RF switching; and risk-triggered variable-$K$ probing (`fig6b`) as future work. | — | `FINAL_REPRODUCIBILITY_SCOPE.md`, `PHYSICAL_LAYER_DEPLOYMENT_AUDIT.md` |
| **VIII. Conclusion, Acknowledgment & References** | 1.5 pg | Concise summary of verified findings; explicit IEEE TVT Rule 9 AI-assistance disclosure in Acknowledgment; 48 Crossref-verified references. | — | `references.bib` (`48` entries) |

---

## 2. Mandatory Mathematical Equations & Definitions

Authors should include and verify these exact equations in Sections III–V:

1. **Best-of-Shortlist Power Deficit & Capped Facility-Location Utility (`C = 15 dB`):**
   $$\Delta(S; P) \triangleq P^\star - \max_{b \in S} P(b) \ge 0, \qquad U_C(S; P) \triangleq C - \min\big(C,\, \Delta(S; P)\big) = \max_{b \in S}\big[C - (P^\star - P(b))\big]_+.$$
2. **Equal-Scenario Macro Endpoints (3-Seed Mean):**
   $$\text{Within-}\eta\text{ dB} = \frac{100}{4|\mathcal{S}_{\text{seed}}|}\sum_{r \in \mathcal{S}_{\text{seed}}}\sum_{s=36}^{39}\frac{1}{N_s}\sum_{i=1}^{N_s}\mathbb{I}\!\big[\Delta(S_{i,r}; P_i) \le \eta\big], \qquad \text{APL} = \frac{1}{4|\mathcal{S}_{\text{seed}}|}\sum_{r \in \mathcal{S}_{\text{seed}}}\sum_{s=36}^{39}\frac{1}{N_s}\sum_{i=1}^{N_s}\Delta(S_{i,r}; P_i).$$
3. **Backward Slot-Removal Derivative & Forward Rescue Derivative (`f14_db_targets`):**
   $$L_k(P) = U_C(S_0; P) - U_C(S_0 \setminus \{b_k\}; P), \qquad G_c(P) = U_C(S_0 \cup \{c\}; P) - U_C(S_0; P).$$
4. **Exact Pointwise 1-Exchange Sandwich (Proposition 3):**
   $$G_c(P) - L_k(P) \;\le\; U_C\big((S_0 \setminus \{b_k\}) \cup \{c\}; P\big) - U_C(S_0; P) \;\le\; G_c(P) \qquad \forall k \in \{1..5\},\; c \notin S_0.$$
5. **Blended Surrogate Action Score & Exclusion Gate (`decode_f14`):**
   $$\widehat{J}(a \mid x) = (1 - w_{\text{dB}})\widehat{J}_{\text{3dB}}(a \mid x) + \frac{w_{\text{dB}}}{C}\widehat{J}_{\text{15dB}}(a \mid x), \qquad S(x) = \begin{cases} S_{a^\star}(x), & \hat{p}_{\mathrm{excl}}(x) > \gamma \text{ and } \widehat{J}(a^\star \mid x) > \tau, \\ S_0(x), & \text{otherwise.} \end{cases}$$
6. **Physical-Layer Time Scales & Analytical Effective Spectral Efficiency:**
   $$T_{c,\text{small}} \approx \frac{c}{2 f_c v} = 83.33~\mu\text{s}, \qquad \Delta t_{\text{beam}} = \frac{\text{HPBW}}{v_\perp / d}, \qquad \eta_{\text{eff}}(\gamma_0, T_f) = \max\!\left(0, 1 - \frac{K t_p}{T_f}\right)\mathbb{E}\!\left[\log_2\!\big(1 + \gamma_0 10^{-\Delta(S;P)/10}\big)\right].$$

---

## 3. Claims Strictly Excluded from the Manuscript

1. **Exclude** any claim of novel GPS+RGB architecture or positive camera utility across V2V scenarios.
2. **Exclude** direct numerical accuracy leaderboard claims against `64`-beam / random-split papers (`mollah2025globecom`) or LiDAR-dependent systems (`gao2026clbp`).
3. **Exclude** describing `oracle_173action_ceiling_diag` (`95.00%`, `0.9975 dB`) as an achievable/deployable predictor.
4. **Exclude** describing $t_p = 100~\mu\text{s}$ or $\eta_{\text{eff}}$ (`2.831` / `4.218 bps/Hz`) as measured over-the-air radio throughput or hardware latency.
5. **Exclude** claiming real-time `< 20 ms` single-frame edge execution for uncompiled Python `f14` (`B=1` is `147.39 ms`; `0.372 ms/win` is `B=512` batched throughput).
6. **Exclude** claiming `4,000` bootstrap draws overcome finite `13`-block uncertainty, or claiming external generalization to new cities, routes, or antenna arrays.
7. **Exclude** legacy `4.16 ms` coherence time, synthetic `PAR-Net/KM-ACC` (`81.10%`), IID frame $z$-tests, or claiming the dataset was collected in Bangladesh (it is a US DeepSense 6G testbed).

---

## 4. Citation & IEEE TVT Formatting Checklist

- [x] `paper/TVT/references.bib` contains **48 verified references** (`46` Crossref DOIs + `2` primary URLs), zero HTML entities, balanced braces, verified by `tests/test_paper_assets.py::test_bibtex_valid`.
- [x] `paper/TVT/author_template.tex` uses `\documentclass[10pt,journal,letterpaper]{IEEEtran}`, includes `\usepackage{multirow}`, embeds `tab1..6` and `fig1..6`, and has balanced `\begin`/`\end` environments verified by `test_author_template_structure_and_links`.
- [ ] Keep the [synthetic study](results/dhaka_v2/README.md) in the appendix after the conclusion. Account for Table X in the final page budget. Report the reference geometry advantage and adverse mounting-error result alongside GPS-noise resilience.
- [ ] Human authors write Sections I–VIII prose, verify all `\cite{...}` keys compile cleanly via `pdflatex` + `bibtex` + `pdflatex` $\times 2$ in Overleaf / TeX Live, inspect wide `table*` (including `tab9` and `tab10`) column widths, and confirm total page count $\le 14$ pages.
