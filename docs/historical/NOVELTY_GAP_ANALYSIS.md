# Prior work and scope of the empirical claim

| Source | Established work | Scope of the present comparison |
|---|---|---|
| [Va et al., inverse multipath fingerprinting](https://arxiv.org/abs/1705.05942) | Position-conditioned candidate selection under a training budget using power-loss probability in V2I | The concept of selecting a subset to avoid excessive power loss predates this study. Here the selector varies positions in one GPS ordering on paired V2V recordings. |
| [DeepSense-V2V](https://doi.org/10.1109/TVT.2025.3578349) and [challenge](https://deepsense6g.net/beam_prediction_challenge_2023) | Sensor platform, position extrapolation and power scoring | The four recordings are reused. The local estimand is within-3-dB success at five, equally weighted by scenario. |
| [Morais et al.](https://doi.org/10.1109/ICC45041.2023.10278998) | Position-assisted prediction using GPS | GPS is an established competitive baseline. |
| [Charan et al.](https://doi.org/10.1109/WCNC51071.2022.9771835) | Vision and position fusion with measured mmWave signals | Sensor fusion itself is prior work. |
| [Fabiani et al.](https://doi.org/10.1109/IEEEConf60004.2024.10942842) | Front/rear and GPS shifted-window prediction with exact and power metrics | Our fixed encoder and pooling are adaptations. The question concerns paired changes against learned GPS. |
| [Mollah et al.](https://arxiv.org/html/2509.11112v1) | Multimodal and unimodal comparisons on four V2V scenarios | Their 64-beam within-scenario setup differs from the 256-beam excluded-scenario analysis. |
| [BeamBench, author manuscript](https://alloulah.github.io/docs/Arnold22_BeamBench.pdf) | Multimodal distribution shift | Prior evidence for shift. Publication status for this version remains unverified. |
| [Wang et al.](https://doi.org/10.1109/PIMRC69400.2026.11711825) | Power-informed ranking and cross-environment few-shot adaptation | No target-fold adaptation here. |
| [Huo et al.](https://ieeexplore.ieee.org/abstract/document/11711703) | Stage-wise and language-model fusion show differing scenario dependence | The S39 exception must be interpreted alongside matched learned GPS. |

The defensible question is how five choices from a GPS ordering convert available power into useful selections and how often a learned ranking supplies an alternative missed by both controls. Separate eligible-set coverage from conditional selection quality and from radio feasibility. The identity splitting success into exact and alternative-only components follows directly from set inclusion. The targeted sources do not establish global priority for this diagnostic or a rank-spread algorithm. Different codebooks, splits, adaptation and power endpoints prevent a common leaderboard. See the [earlier source register](NOVELTY_AND_RELATED_WORK_AUDIT.md) for additional comparisons.
