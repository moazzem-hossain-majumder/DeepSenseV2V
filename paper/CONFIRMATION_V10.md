# Prospective analytical replication

Freeze this protocol and src/confirmation_v10.py in Git before execution. Use the simulator and analytical tracker from 1fb5cd9, unchanged, and its existing sim_3gpp_choice.json. The earlier 96-drive experiment and its manifest first appeared together in 778acc3. That record alone cannot establish a prospective freeze.

The new experiment uses one previously unused seed 91478261 with 32 urban and 32 highway simulated drives per condition, 200 frames each. Exclude the first 27 from scoring. Reuse the seed across all eight combinations of GNSS noise (0.25, 0.75, 1.5, 2.5 m) and blockage parameter (0, 0.25). Treat the conditions as paired sensitivity checks. They do not constitute 512 independent drives.

The primary comparison is the arithmetic mean of eight within-3-dB coverage differences in percentage points between imm_bayes_frozen1 and fixed_hybrid1. Both use five probes and one-slot RF feedback. Report the sign in each condition, the full range and mean, including unfavorable results. The other outputs are descriptive only. No tuning or seed substitution. This tests the analytical tracker with the simulator's ULA kernel and prior. The measured-data tree model is outside this replication.

Run python -m src.confirmation_v10. Record the protocol commit alongside the result. Use the same seed for any recovery from an operational failure.
