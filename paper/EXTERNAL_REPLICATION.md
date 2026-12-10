# External replication protocol, 8 December 2026

Prospective analysis for independently acquired drives. The repository raw-data inventory identifies scenarios 36–39 only. The reserved calibration and test blocks from those recordings stay outside this protocol.

Before looking at outcomes, register the acquisition IDs, location, collection dates, eligibility, fixed sample size and recording boundaries. Require identifiable independent drives, comparable front/rear GPS-camera inputs, compatible beam ordering and all 256 measured powers at the nominal 0.5-second target horizon. Verify the physical beam mapping and timing from acquisition documentation. Keep a record of excluded drives and reasons.

Apply the six pooled checkpoints below using the original fitted GPS transforms, fixed image encoder, tie-breaking convention and five-beam output. No new fitting or threshold selection. Primary external endpoint is the paired RGB-minus-GPS difference in the proportion of all windows where the five beams miss the labeled strongest beam but include an alternative within 3 dB of maximum power. Pair identical windows across arms, average seeds within windows and weight independent drives equally. Report each drive and an interval resampling whole drives with replacement (4,000 draws, seed 218); with one drive report the descriptive result only. Record exact hits, within-3-dB success and best-of-five loss separately. Report inconclusive or opposite results. This tests the frozen pooled models on new drives; transfer-fold estimates in the original paper used different training samples.

## Frozen checkpoints

- Seed 42, GPS, results/swin_comparison_v1/stage269/best.pt, SHA-256 72510c0ce129dad5484caca13041cdecad63123c8acb15b19804d1d27e75d913
- Seed 42, RGB + GPS, results/swin_comparison_v1/stage270/best.pt, SHA-256 2b600cfc96cf8310420e15dedb0885f57ecb4aeb0053d337a480d2b20badf3ca
- Seed 7, GPS, results/swin_comparison_v1/stage279/best.pt, SHA-256 4ab5af5a28eea801e1623a734d1fb45d3f7d3fbbf27bd7b1b0b2c415f5b78046
- Seed 7, RGB + GPS, results/swin_comparison_v1/stage280/best.pt, SHA-256 d7b89b00ec78090332aa81692b14373f800a49a030f4ca74572931f59e689489
- Seed 13, GPS, results/swin_comparison_v1/stage289/best.pt, SHA-256 f8944249247cc1991f8155c1942018d348775792914d380120aacefc4abf50f1
- Seed 13, RGB + GPS, results/swin_comparison_v1/stage290/best.pt, SHA-256 73a7b98c21dc00849af31f7a3e967c96677974c71289b958dbeaf280dae86345

## Pending external scoring

No independent acquisitions have been scored. Use one independently acquired drive per route for the current scorer. Before observing outcomes, register the sample size and drive list. Verify a common time base, sensor clock offsets and their uncertainty, the five historical observations, target horizon, compatible panel order, GPS transforms and both image streams. Exclude a drive before scoring if that provenance or causal input availability cannot be established. Preserve the signed acquisition manifest separately. All registered external drives are evaluation-only.

Run python -m src.external_drive_score FOLDER with registration.json containing a drives list. Each entry records id, route, date, location, blocks, clock_evidence, codebook_evidence and preprocessing_sha256. Each ID names one ID.npz file. Supply ids and blocks vectors and a window-by-256 profiles array in dB. Each of the six stage names above (for example stage269) names a window-by-five array of distinct zero-based integer predictions. Also supply stage269_ids and stage269_sha256 and their equivalents per stage. The scorer checks declared checkpoint hashes, pairing and block membership. A data custodian must verify the actual model execution, physical timing, transforms and independence before accepting those declarations.

An entirely negative drive interval supports directional replication. A wholly positive interval contradicts it. Otherwise report uncertainty. With one drive report descriptive observations only. Treat exact hits, total success and dB loss as secondary.
