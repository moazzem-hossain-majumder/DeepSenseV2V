# Literature and gap review, 8 December 2026

## Alternate manuscript bibliography

Title-level Crossref and OpenAlex screening. A matching title alone does not validate bibliographic details or experimental comparability.

1. Wireless communications and applications above 100 GHz: Opportunities and challenges for 6G and beyond — Title match. Check author, venue and year against [Wireless Communications and Applications Above 100 GHz: Opportunities and Challenges for 6G and Beyond](https://doi.org/10.1109/access.2019.2921522).
2. A survey on 5G V2X: Concepts, architecture, technologies, and challenges — Metadata lookup inconclusive. Exclude pending verification.
3. Millimeter wave vehicular communication to support massive automotive sensing — Indexed title match, 2016. [Record](https://doi.org/10.1109/mcom.2016.1600071cm).
4. Channel estimation and hybrid precoding for millimeter wave cellular systems — Indexed title match, 2014. [Record](https://doi.org/10.1109/jstsp.2014.2334278).
5. Toward 6G networks: Use cases and technologies — Indexed title match, 2020. [Record](https://doi.org/10.1109/mcom.001.1900411).
6. Out-of-band millimeter-wave beam tracking for vehicular communication — Exact title unverified. Exclude from novelty and performance claims.
7. Beam tracking for mobile millimeter wave communication systems — Title match. Check author, venue and year against [Beam tracking for mobile millimeter wave communication systems](https://doi.org/10.1109/globalsip.2016.7905941).
8. Deep learning coordinated beamforming for highly mobile millimeter wave systems — Indexed title match, 2018. [Record](https://doi.org/10.1109/access.2018.2850226).
9. Deep learning-based predictive beamforming for mmWave vehicular networks — Metadata lookup inconclusive. Exclude pending verification.
10. Multimodal sensor-aided beam tracking for vehicular mmWave communications — Metadata lookup inconclusive. Exclude pending verification.
11. ViWi: A multi-modal dataset for deep learning-based wireless communications — Metadata lookup inconclusive. Exclude pending verification.
12. Millimeter wave base station selection using environment sensing: Deep learning with cameras — Exact title unverified. Exclude from novelty and performance claims.
13. Sub-6 GHz assisted mmWave beam selection and tracking for mobile V2X — Metadata lookup inconclusive. Exclude pending verification.
14. Deep multimodal learning for proactive beam tracking in connected automated vehicles — Metadata lookup inconclusive. Exclude pending verification.
15. Trajectory-informed recurrent neural networks for millimeter-wave vehicular link maintenance — Metadata lookup inconclusive. Exclude pending verification.
16. Diffusion-based generative beam forecasting using radar and multimodal sensing — Exact title unverified. Exclude from novelty and performance claims.
17. Conformalized learning-based beam prediction for 6G vehicular networks — Metadata lookup inconclusive. Exclude pending verification.
18. Adaptive mmWave beam tracking using extended Kalman filtering and residual learning — Metadata lookup inconclusive. Exclude pending verification.
19. Model-driven deep learning for MIMO detection — Indexed title match, 2020. [Record](https://doi.org/10.1109/tsp.2020.2976585).
21. A gentle introduction to conformal prediction and distribution-free uncertainty quantification — Metadata lookup inconclusive. Exclude pending verification.
22. Adaptive conformal inference under distribution shift — Indexed title match, 2021. [Record](https://doi.org/10.48550/arxiv.2106.00170).

20. Vovk, Gammerman and Shafer, Algorithmic Learning in a Random World. Conformal inference background. The beam study did not test a conformal controller.

## Procedure and result comparison

- Alkhateeb et al. introduced the multimodal dataset; Morais et al. documented the V2V platform. These establish data provenance. The official 2023 challenge already forecast beams using GPS and camera observations and scored power loss. Its evaluation windows differ from our local blocked validation. [DeepSense 6G](https://doi.org/10.1109/MCOM.006.2200730) · [DeepSense-V2V](https://arxiv.org/abs/2406.17908) · [Challenge baseline](https://github.com/DeepSense6G/Multi-Modal-V2V-Beam-Prediction-Challenge-2023-Baseline)
- Morais et al. studied GPS prediction; Charan et al. studied combined vision and position on real measurements. Both precede the modality concept. Neither result supplies a matched score for our V2V windows. [GPS](https://arxiv.org/abs/2205.09054) · [Vision and position](https://doi.org/10.1109/WCNC51071.2022.9771835)
- Fabiani et al. used front/rear cameras and GPS, a nominal 500-ms horizon and shifted-window fusion. They report up to 7 dB power-loss reduction against a linear GPS baseline. Our learned GPS ablation, frozen encoder and blocked folds differ. The alternate audit misidentifies the venue; the verified paper appeared at Asilomar. [Paper](https://doi.org/10.1109/IEEEConf60004.2024.10942842)
- Mollah et al. used the same four scenarios, separate random 60/20/20 partitions and a 64-beam task. Their reported top-15 and power-loss results cannot rank our five-beam, 256-class protocol. [Methods and results](https://arxiv.org/html/2509.11112v1)
- BeamBench, the ITU transformer study and Wang et al. already investigate generalization. Their methods include unimodal/multimodal comparisons, distance-based accuracy or adaptation using target examples. The ITU study reports 78.44% distance-based accuracy for image and GPS. That percentage uses a different score from our 78.04% geometry power success. [BeamBench](https://alloulah.github.io/docs/Arnold22_BeamBench.pdf) · [ITU](https://www.itu.int/pub/S-JNL-VOL4.ISSUE3-2023-A33) · [Wang et al.](https://doi.org/10.1109/PIMRC69400.2026.11711825)
- Nazar et al. evaluated sensor combinations for infrastructure-to-vehicle prediction. Gao et al. studied camera/LiDAR fusion with missing modalities. CLBP means cross-modal loss-tolerant beam prediction in that paper. It provides no evidence of conformal risk guarantees. [Nazar et al.](https://repository.kaust.edu.sa/bitstreams/d571512f-2bcb-4010-a154-2425fac05605/download) · [Gao et al.](https://doi.org/10.1109/TMC.2026.3674213)

## Decision

The completed work measures the incremental camera contribution and partitions within-3-dB successes into exact hits and alternative-beam successes on identical windows. The alternative-beam result is post hoc. The original pooled-minus-transfer contrast was inconclusive; the predefined performance gate was missed. Candidate exclusion explains 84.7% of severe misses for one specified shortlist model. This is an offline power criterion, not proof of physical link outage. A claim of being first, outperforming published systems, or establishing a general effect on new routes exceeds the evidence. A frozen replication on independently acquired drives would strengthen external validity. Calibration and final test remain reserved. The alternate manuscript has been retired and the novelty audit now points to this corrected assessment. The TVT pre-submission review documents the human-authorship and venue requirements.
