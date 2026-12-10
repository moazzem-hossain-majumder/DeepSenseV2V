# Temporal GPS and two-view RGB fusion

Primary comparison is the 1.6-second trajectory model plus both cameras' temporal change descriptors versus the exact GPS shift_9 reference (84.80455770680683%). Use nine synchronized observations two frames apart and the same 28 five-beam actions, Extra Trees settings, label, scenario splits and seed. Only the other three training shards fit each fold. Freeze all models before validation scoring. No calibration or final test.

Use the cached ImageNet EfficientNet-B3 four spatial cells per camera and verify original five-frame averages against isolated shards. For each camera, measure cosine changes between adjacent observed times across cells and between first and last frames. Summarize mean, variability, recent change, long change, left-right asymmetry and top-bottom asymmetry. No future frame or sequence crossing. Fall back to the archived GPS choices on the first eight windows per sequence. These are appearance-change proxies, not optical flow.

Secondary controls include each camera alone with GPS, current-frame spatial appearance summaries with GPS, and both temporal views randomly permuted together across training windows within each training scenario (seed 218 plus scenario, validation inputs unchanged). Also evaluate the arithmetic mean of GPS and two-view predicted action gains. Refit GPS and require exact agreement with archived choices. No model selection on validation. A gain over GPS alone is insufficient to attribute improvement to time alignment without comparing controls.

Report all-window equal-scenario success within 3 dB, mean deficit, transitions, and descriptive paired block ranges (4000 draws, seed 218). Report eligible-only rates separately. All scenarios are reused development data.
