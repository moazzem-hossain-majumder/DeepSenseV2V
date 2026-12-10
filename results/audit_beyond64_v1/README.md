# Mandatory Audit: Codebook, Wrapping, Power Quality, and Beam 32/33 Concentration

Generated strictly on `isolated_v1` shards and archived `beyond64_v1` predictions (zero calibration/test reads).

## 1. Integrity & Codebook Semantics Verification
- **Isolated shards SHA-256 & Stage 44 profiles:** Exact match across Scenarios 36–39 (`gps` replay = `84.80456%`).
- **Codebook layout (`src/beam_reconstruction.py`):** 4 subarrays × 64 beams = 256 zero-based indices (`pwr1`: 0–63, `pwr2`: 64–127, `pwr3`: 128–191, `pwr4`: 192–255). Indices are codebook ordering IDs, **not** calibrated physical azimuth angles; cross-panel continuity is not physically guaranteed.
- **Circular boundary wrapping (`beyond64.py`):** Across `249645` single-beam relative candidate checks (`REL`), `99494` (`39.85%`) wrap across `255 <-> 0` and `242583` (`97.17%`) jump across 64-beam array boundaries.

## 2. Power Profile Quality (Validation)
```
       n  n_seq     min_db    max_db  nonfinite  clipped_entries  tie_windows  adjacent_duplicate_windows  mean_frame_delta_db  argmax_change_rate  k64_excluded_count  k64_excluded_pct
36  5236     28 -40.760761 -1.204100          0                0            0                           0             0.496144            0.366551                 549         10.485103
37  4862     26 -30.500114  1.187216          0                0            0                           0             0.586725            0.430728                   3          0.061703
38  3366     18 -36.354992  0.379252          0                0            0                           0             0.639815            0.379032                 555         16.488414
39  3179     17 -35.883556 -0.502712          0                0            0                           0             0.618452            0.373498                 842         26.486316
```

## 3. Beam 32/33 vs Neighbor Indices (Validation)
```
                          mean_db  within_3db_pct  argmax_pct  excl_rescue_count
scenario group                                                                  
36       beam_32_33       -21.642          71.620       5.071            289.000
         neighbors_24_41  -29.556          14.230       0.764             79.917
         other_centers    -32.195          21.641       7.212             96.800
37       beam_32_33       -18.119          47.285      12.803              0.000
         neighbors_24_41  -22.603          10.049       1.625              0.000
         other_centers    -22.923          21.094       3.400              0.000
38       beam_32_33       -15.082          47.891       4.649            255.500
         neighbors_24_41  -20.992          12.530       1.508            113.417
         other_centers    -26.456          14.848       4.664             99.000
39       beam_32_33        -7.244          86.489      27.178            837.000
         neighbors_24_41  -17.801           8.433       0.737             70.667
         other_centers    -23.119          28.433       3.259            285.500
```

## 4. K64 Exclusions & Dominant Blocks (Validation)
```
 scenario  block    n  k64_excl  k64_excl_pct  beam32_excl_rescue  beam33_excl_rescue  beam32_argmax  beam33_argmax  argmax_p0_pct  argmax_p1_pct  argmax_p2_pct  argmax_p3_pct
       36     10  748         0          0.00                   0                   0            105             14         100.00           0.00           0.00           0.00
       36     11 3366       484         14.38                  94                 484             65            147         100.00           0.00           0.00           0.00
       36     12 1122        65          5.79                   0                   0             48            152          78.79           1.96           0.00          19.25
       37     10  561         0          0.00                   0                   0            109             92         100.00           0.00           0.00           0.00
       37     11 3740         3          0.08                   0                   0            636            408          73.56           1.31          25.11           0.03
       37     12  561         0          0.00                   0                   0              0              0           0.00           0.00         100.00           0.00
       38     13  748         0          0.00                   0                   0             70             21          83.82           6.28           0.00           9.89
       38     14 1683       495         29.41                 493                  18             79             40         100.00           0.00           0.00           0.00
       38     15  935        60          6.42                   0                   0             73             30          76.58          23.42           0.00           0.00
       39      8 2057       782         38.02                 782                 782            529            445         100.00           0.00           0.00           0.00
       39      9 1122        60          5.35                  55                  55            426            328          96.17           0.00           0.00           3.83
```

## 5. Archived `beyond64_v1` Concentration & Post-Hoc Sensitivity
Note: Omitting beam `{32, 33}` or Scenario 39 below is strictly a post-hoc diagnostic check.
```
     arm  macro_pct  delta_gps_pp  gains  losses  top_gain_beam  top_beam_gains  top_beam_share_pct  beam32_33_gains  beam32_33_share_pct top_gain_block  top_block_gains  blocks_38_14_39_8_gains  blocks_38_14_39_8_share_pct  posthoc_omit39_delta_pp  posthoc_drop_beam32_33_delta_pp
 primary    87.6207        2.8161    476     113             32             157             32.9832              307              64.4958          38:14              225                      432                      90.7563                   1.6682                           0.4669
relative    87.8457        3.0411    484      84             32             203             41.9421              208              42.9752          38:14              336                      429                      88.6364                   3.1636                           1.4897
   fixed    89.3588        4.5542    665      97             33             665            100.0000              665             100.0000           39:8              625                      625                      93.9850                  -0.6070                          -0.6754
  single    88.6701        3.8655    589     110             33             571             96.9440              572              97.1138           39:8              541                      548                      93.0390                  -0.6130                          -0.6328
  double    86.9006        2.0960    379     108             32             179             47.2296              184              48.5488          38:14              250                      322                      84.9604                   2.0607                           0.7229
    zero    87.5343        2.7298    485     141             32             157             32.3711              308              63.5052          38:14              233                      441                      90.9278                   1.5636                           0.3727
  strict    87.6118        2.8073    453      87             32             157             34.6578              292              64.4592          38:14              218                      409                      90.2870                   1.7823                           0.5761
```
