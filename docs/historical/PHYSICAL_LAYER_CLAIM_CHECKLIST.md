# Physical-layer claims for author review

| Quantity | Source or calculation | Allowed interpretation |
|---|---|---|
| Forecast horizon | Logged input-to-target timestamps, median 0.500 s, observed range 0.485–0.513 s. [Timing provenance](paper/SENSOR_TIMING_PROVENANCE.md) | Dataset prediction interval. Physical synchronization of both camera streams remains uncertain. |
| Small-scale phase | At 60 GHz and assumed radial speed 15 m/s, wavelength about 5 mm and LOS shift about 3 kHz. Half-cycle 166.7 μs. Isotropic Clarke amplitude correlation 0.5 occurs at 80.7 μs. [Calculation](results/statistical_audit/illustrative_doppler.csv) | State velocity, scattering and correlation convention. A single frequency offset can rotate phase with stable received power. |
| Directional Doppler dispersion | Distribution of projected path velocities and arrival angles. [Va, Choi and Heath](https://arxiv.org/abs/1511.02937) | A directional channel can have a different Doppler spread from an isotropic one. No path-resolved dispersion measurement here. |
| Beam-alignment coherence | Tolerable pointing error divided by angular rate in a local constant-rate approximation | Needs beam pattern, relative translation, range and vehicle rotation. Codebook indices alone supply neither angle nor a retention time. |
| MAC scheduling and probe duration | Illustrative serial dwell of 100 μs gives 0.5 ms for five or 25.6 ms for 256. A 20 ms frame cannot contain the latter serial sweep. [Budget inputs](results/statistical_audit/illustrative_airtime.csv) | Frame, dwell and panel parallelism are assumptions. Width 20 or 40 limits candidate scoring. Each selector returns five. |
| Feedback and processing | Switching, inference, contention, feedback and retries require a specified implementation | End-to-end latency, throughput and packet outage require radio observations or separately validated models. Remove the previous peak-Gbps ranking. |
| Oracle power deficit | Under the separate K20 scorer every eligible candidate exceeded 10 dB loss on 14.230% of windows. The remaining 2.568 pp of misses occurred during ranking. | This partitions the 16.797% severe misses at one offline threshold. It does not partition mean dB loss or measure failed packet delivery. |

The standards describe training procedures. They do not supply the assumed per-direction timing for this dataset. [IEEE 802.11ad](https://doi.org/10.1109/IEEESTD.2012.6392842) · [IEEE 802.11ay](https://doi.org/10.1109/IEEESTD.2021.9502046) · [Detailed physical audit](PHYSICAL_LAYER_VALIDATION.md)
