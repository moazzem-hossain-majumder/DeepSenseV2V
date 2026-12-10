# Matched Simple Five-Probe Controls vs Archived Beyond-K64

All controls fitted strictly on the 3 outer training scenarios without calibration/test access.

```
               method     s36     s37     s38     s39   macro  delta_gps_pp  delta_ref_pp  loss_db  loso_gps_omit39  rescued  gains  losses   one   two
        gps_unchanged 88.2162 98.5397 80.8675 71.5948 84.8046        0.0000       -2.8161   4.5967           0.0000        0      0       0     0     0
       const_rescue_1 87.5286 97.9432 79.7386 96.7600 90.4926        5.6880        2.8719   2.7960          -0.8043      797    803     106 12052     0
   const_rescue_1_any 87.5286 97.4907 79.7386 67.6313 83.0973       -1.7072       -4.5234   4.6949          -0.9551        0      0     251 15656     0
const_rescue_1_allwin 87.4523 97.4702 79.7089 67.5370 83.0421       -1.7625       -4.5786   4.6955          -0.9974        0      0     260 16352     0
       const_rescue_2 88.1589 98.4574 79.7683 87.6062 88.4977        3.6931        0.8770   2.6118          -0.4129      523    529      64     0  1848
        fixed_5_nogps 90.4125 91.6495 19.5187 87.5747 72.2889      -12.5157      -15.3318   3.7780         -22.0142     1324   1423    3200     0     1
     fixed_rel_offset 87.7769 97.4496 83.5116 70.3366 84.7687       -0.0359       -2.8520   3.6913           0.3716      226    226     253 15931     0
       fixed_rel_pair 87.6432 97.1411 84.1355 72.1296 85.2624        0.4578       -2.3583   2.9462           0.4321      391    391     362     0 15931
         arch_primary 88.1589 98.3135 86.1557 77.8547 87.6207        2.8161        0.0000   2.6669           1.6682      475    476     113  9249  1638
        arch_relative 88.1589 98.3135 90.6417 74.2686 87.8457        3.0411        0.2250   2.5409           3.1636      484    484      84  6025  2100
           arch_fixed 87.8533 98.4780 79.4712 91.6326 89.3588        4.5542        1.7381   2.8009          -0.6070      662    665      97  9901     0
```

Key check: compare `const_rescue_1` vs `arch_fixed` and `fixed_rel_offset` vs `arch_relative` to isolate context-dependent switching value over constant training-selected actions.
