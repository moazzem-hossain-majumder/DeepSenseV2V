# Physical-Layer Mathematics & Deployment Realism Audit

**Status:** Authoritative Phase 6 PHY & System Timing Audit  
**Authoritative Inputs Read:** `AUDIT/PHYSICAL_LAYER_CORRECTIONS.md`, `results/locked_eval_v1/inference_latency.csv`, `results/locked_eval_v1/hardware_env.json`, `results/locked_eval_v1/spectral_efficiency.csv`, `results/locked_eval_v1/spectral_efficiency_vs_frame.csv`.

---

## 1. Strict Epistemic Boundary Across Physical-Layer Quantities

A central requirement for IEEE TVT credibility is never conflating offline empirical dataset powers, closed-form analytical MAC overhead formulas, and measured Python compute benchmarks with live radio-frequency (RF) measurements. Every physical-layer number in this repository falls into one of four strictly distinct categories:

| Quantity / Metric | Category | Exact Value(s) | Underlying Basis & Conditions | What It Must **NOT** Be Claimed As |
|---|---|---|---|---|
| **Measured 256-Beam Power Profile (`profiles`)** | Offline Empirical Dataset Measurements | DeepSense 6G 60 GHz Scen. 36–39 (`N=104,903` total windows; `19,631` test windows) | Real-world 4×64 phased-array RSS measurements recorded offline across US highway/urban V2V drives. | Does **not** measure closed-loop adaptive switching transient, packet-error rate, or closed-loop feedback loss. |
| **Within-3 dB, Within-1 dB, APL (dB), Sev >10 dB** | Offline Replay Power Utility | `f14` locked test: `84.11%` 3 dB, `65.73%` 1 dB, `2.8843 dB` APL, `9.80%` sev | Evaluated by taking `max_{b in S_5} P(b)` against true full 256-beam peak on saved test frames. | Equivalent to upper-bound best-of-5 physical selection assuming negligible probing drift inside `T_p = 0.5 ms`. |
| **Probing Duration (`T_p`), Overhead Fraction, Spectral Efficiency (`SE_eff`)** | **Analytical Model / Standard-Derived Proxy** | `T_p = 100 us/probe`, `K=5 -> 0.5 ms` vs `K=256 -> 25.6 ms`; at `SNR=10 dB, T_f=20 ms`: `f14 SE_eff = 2.831 bps/Hz`, `gps = 2.677`, `serial-64 oracle = 2.041`, `exhaustive-256 = 0.000` | Idealized IEEE 802.11ad/ay sector-sweep duration assumption `100 us/beam` + normalized Shannon cap proxy `(1 - K*T_p/T_f) * E[log2(1 + SNR * 10^(-loss/10))]`. | **NOT** measured RF hardware latency, PHY packet timing, or live testbed MAC throughput! |
| **Model Compute Latency (`B=1` vs `B=512`)** | Measured Local Compute Benchmark | `f14` CPU `B=1: 147.39 ms` (`IQR 16.80 ms`), `B=512: 0.372 ms/win`; `f12` CUDA `B=1: 24.63 ms`, `B=512: 0.1333 ms/win` | Measured end-to-end Python/sklearn (`1.9.0`) & PyTorch (`2.5.1+cu121`) inference on AMD Ryzen CPU / NVIDIA RTX 4060 (`seed=218`). | `B=512` throughput (`0.372 ms/win`) is **NOT** single-frame edge latency; `B=1` CPU (`147.39 ms`) exceeds a `20 ms` frame period! |

---

## 2. Coherence-Time Error Rectification & Physical Time-Scale Separation

Early repository reports contained a factor-of-50 arithmetic mistake stating $T_c \approx c / (2 f_c v) = 4.16\text{ ms}$ at $f_c = 60\text{ GHz}, v = 30\text{ m/s}$. The verified calculation (`AUDIT/PHYSICAL_LAYER_CORRECTIONS.md`) is:

1. **Maximum Doppler Shift:**
   $$f_{d,\max} = \frac{v f_c}{c} = \frac{30 \times 60 \times 10^9}{3 \times 10^8} = 6{,}000\text{ Hz} = 6.0\text{ kHz}.$$
2. **Small-Scale Phase Coherence Time (isotropic Clarke/Jakes proxy):**
   $$T_{c,\text{small}} \approx \frac{1}{2 f_{d,\max}} = \frac{3 \times 10^8}{2 \times 60 \times 10^9 \times 30} = 8.333 \times 10^{-5}\text{ s} = 83.33\ \mu\text{s}.$$
3. **Directional Beam-Dwell / Spatial Alignment Coherence Time ($\Delta t_{\text{beam}}$):**
   Following Va et al. (`va2016beamwidth`, IEEE TVT 2017), directional narrow beams suppress angular Doppler spread, so *spatial beam index validity* evolves on the **macro-kinematic angular drift scale** rather than $83.33\ \mu\text{s}$ carrier phase variations:
   $$\Delta t_{\text{beam}} = \frac{\text{HPBW}}{\dot{\theta}}, \quad \dot{\theta} = \frac{v_{\perp}}{d}.$$
   For $\text{HPBW} \approx 5.0^\circ \approx 0.08727\text{ rad}$ (64-element horizontal ULA / 256-beam 4-panel grid):
   - Typical highway parallel motion ($v_{\perp} = 10\text{ m/s}, d = 20\text{ m}$): $\Delta t_{\text{beam}} \approx \mathbf{174.5\text{ ms}}$.
   - Severe close-range lateral maneuver ($v_{\perp} = 30\text{ m/s}, d = 10\text{ m}$): $\Delta t_{\text{beam}} \approx \mathbf{29.1\text{ ms}}$.

**System Consequence:**  
Because spatial beam dwell ($\sim 29\text{--}175\text{ ms}$) exceeds a $T_f = 20\text{ ms}$ management interval while $T_{c,\text{small}} = 83.33\ \mu\text{s}$ is compensated per-packet by OFDM/SC-FDE pilots, **shortlist probing (`5 × 100 μs = 0.5 ms`, `2.5%` overhead)** easily fits within spatial beam coherence. Conversely, a full **`256`-beam exhaustive sweep (`25.6 ms`, `128%` overhead of a `20 ms` frame)** overflows the entire $20\text{ ms}$ frame and approaches worst-case spatial drift (`29.1 ms`). Even a full **`64`-beam single-panel oracle (`6.4 ms`, `32%` overhead)** sacrifices nearly one-third of airtime (`SE_eff = 2.041 bps/Hz` at `10 dB` SNR vs `f14`'s `2.831 bps/Hz`).

---

## 3. Critical Compute Latency Gap (`B=1` vs. `B=512`)

Evaluating `results/locked_eval_v1/inference_latency.csv` exposes a vital practical constraint that must be stated transparently in the paper:

| Method | Hardware | Batch-1 Single Frame (`latency_b1_ms`) | Batch-512 Amortized (`latency_b512_ms_per_win`) | Fits `20 ms` Frame at `B=1`? |
|---|---|---:|---:|---|
| `geometry_contiguous` | CPU | 0.15 ms | 0.009 ms | **Yes** |
| `gps_shift9` | CPU | 13.43 ms | 0.036 ms | **Yes** (marginal with Python overhead) |
| `const_rescue_1` | CPU | 13.47 ms | 0.036 ms | **Yes** |
| `beyond64_primary` | CPU | 26.56 ms | 0.065 ms | **No** (`> 20 ms` in unoptimized sklearn) |
| `f11_synthesis_hgb_panel_slot` | CPU | 74.53 ms | 0.203 ms | **No** |
| **`f14_power_aware_f11`** | **CPU (Python/sklearn)** | **147.39 ms** (`IQR 16.80 ms`) | **0.372 ms** | **No** (Python multi-model `joblib` dispatch overhead) |
| `f12_gpu_neural_setcover` | CUDA RTX 4060 | 24.63 ms | 0.133 ms | Marginal (`> 20 ms`) |
| `f12_gpu_neural_setcover` | CPU | 17.98 ms | 0.741 ms | **Yes** (just under `20 ms`) |

**Why `B=1` CPU is `147.39 ms` while `B=512` is `0.372 ms/win`:**  
`f14` invokes 50+ separate `HistGradientBoostingRegressor` (`5` loss + `45` rescue binary + `5` dB loss + `45` dB rescue) and `ExtraTreesRegressor` Python objects (`164,511` total tree nodes, `24.48 MB`) sequentially per single sample. Each `B=1` Python call pays fixed ~1–2 ms scikit-learn validation/dispatch overhead rather than C computation time (`512` frames take only `~190 ms` total = `0.372 ms/win`).  
**Deployment Implication:** Because the forecast horizon is `+500 ms` (`5` sensor frames ahead), offline computation clearly confirms algorithmic feasibility, **but live per-frame closed-loop execution under a `20 ms` MAC frame budget requires model compilation (e.g., `treelite` / C++ inference, ONNX, or distilling the 100 Python regressors into one compact multi-output model)**—work that has **not** yet been implemented or benchmarked on an SDR/NIC baseband.

---

## 4. Analytical Spectral Efficiency Sensitivity Check (`spectral_efficiency_vs_frame.csv`)

Checking `results/locked_eval_v1/spectral_efficiency_vs_frame.csv` across $T_f \in \{5, 10, 20, 40, 100\}\text{ ms}$ confirms that `f14` (`K=5`, `0.5 ms` sweep) strictly exceeds `serial_k64_oracle` (`6.4 ms` sweep) across every tested frame duration $T_f \le 40\text{ ms}$ because the `64`-beam serial scan loses $16\text{--}100\%$ of the frame to beam training whereas `f14` loses only $1.25\text{--}10\%$. Only when $T_f \ge 100\text{ ms}$ does serial-64 overhead drop low enough (`6.4%`) to approach small-shortlist effective rate—and under vehicular mobility ($29.1\text{ ms}$ worst-case beam coherence), $T_f = 100\text{ ms}$ risks mid-frame beam misalignment.

---

## 5. Minimum Hardware / Over-the-Air Experiments Required Before Live Deployment Claims

To upgrade analytical/offline claims into live RF system validation in future work, three real-radio measurements would be required:
1. Over-the-air 60 GHz SSW beamforming loop measuring true probe-to-feedback MAC latency (verifying actual IEEE 802.11ay SSW + DSP turnaround vs. assumed `100 us/beam`);
2. Live GPS-PPS timestamp synchronization jitter measurement (`< 10 ms` drift budget vs. DeepSense logged `gps` cadence); and
3. Compiled/distilled single-frame C++ inference benchmarking (`< 5 ms` target at `B=1` on embedded automotive SoC).
