# Hybrid backbone: DCT base layer + learned residual layer

Subjects: sub-01, sub-02, sub-03, sub-04, sub-05, sub-06, sub-07, sub-08, sub-09, sub-10 (single trial, mean). Rate = DCT base entropy + residual modeled rate.

| variant | bpp | MSE | NICE@5 | lin@5 | clf@1 |
|---|---|---|---|---|---|
| dct16_2.0 only | 0.073 | 0.498 | 13.7 | 11.7 | 7.0 |
| dct16_2.0 + residual λ=0.5 fid | 0.123 | 0.408 | 16.0 | 14.0 | 12.5 |
| dct16_2.0 + residual λ=0.5 nz | 0.141 | 0.428 | 20.0 | 17.9 | 23.3 |
| dct16_2.0 + residual λ=0.5 nz_feat | 0.172 | 0.437 | 20.6 | 18.7 | 25.1 |
| dct16_2.0 + residual λ=0.05 fid | 0.239 | 0.358 | 17.6 | 15.4 | 16.5 |
| dct16_2.0 + residual λ=0.05 nz | 0.248 | 0.394 | 20.5 | 18.0 | 24.3 |
| dct16_2.0 + residual λ=0.05 nz_feat | 0.272 | 0.404 | 20.8 | 18.7 | 25.8 |
| dct32_2.0 only | 0.147 | 0.449 | 16.0 | 14.2 | 13.3 |
| dct32_2.0 + residual λ=0.5 fid | 0.175 | 0.401 | 16.4 | 14.5 | 13.9 |
| dct32_2.0 + residual λ=0.5 nz | 0.191 | 0.415 | 19.7 | 17.2 | 22.3 |
| dct32_2.0 + residual λ=0.5 nz_feat | 0.222 | 0.420 | 20.4 | 17.8 | 23.9 |
| dct32_2.0 + residual λ=0.05 fid | 0.298 | 0.339 | 17.3 | 15.1 | 15.8 |
| dct32_2.0 + residual λ=0.05 nz | 0.310 | 0.371 | 20.3 | 17.4 | 23.6 |
| dct32_2.0 + residual λ=0.05 nz_feat | 0.341 | 0.380 | 20.8 | 17.9 | 25.1 |
| pure learned fid (exp_rd) λ=0.5 | 0.053 | 0.713 | 12.4 | 11.8 | 8.1 |
| pure learned fid (exp_rd) λ=0.15 | 0.093 | 0.678 | 13.8 | 12.9 | 10.5 |
| pure learned fid (exp_rd) λ=0.05 | 0.148 | 0.664 | 14.3 | 13.3 | 11.1 |
| pure learned fid (exp_rd) λ=0.005 | 0.226 | 0.674 | 13.9 | 13.1 | 10.6 |
| pure learned nz (exp_rd) λ=0.5 | 0.070 | 0.751 | 19.0 | 18.5 | 21.1 |
| pure learned nz (exp_rd) λ=0.15 | 0.114 | 0.727 | 19.3 | 18.8 | 22.3 |
| pure learned nz (exp_rd) λ=0.05 | 0.169 | 0.717 | 19.6 | 18.9 | 22.5 |
| pure learned nz (exp_rd) λ=0.005 | 0.234 | 0.724 | 19.5 | 18.9 | 22.4 |

Per-subject matched-rate deltas (hybrid minus interpolated curve at the hybrid's own bpp; DCT = Pareto envelope of the 10-point DCT grid; nz = pure learned NZ curve, held at its last point above 0.24 bpp, where it is flat):

| hybrid point | ΔMSE vs DCT | ΔNICE vs DCT | Δclf vs DCT | ΔMSE vs pure nz | ΔNICE vs pure nz | Δclf vs pure nz |
|---|---|---|---|---|---|---|
| dct16_2.0 + residual λ=0.5 fid | +0.035 (0/10) | -0.4 (4/10) | +3.0 (9/10) | -0.318 (10/10) | -3.4 (0/10) | -9.8 (0/10) |
| dct16_2.0 + residual λ=0.5 nz | +0.077 (0/10) | +3.0 (10/10) | +10.9 (10/10) | -0.294 (10/10) | +0.6 (10/10) | +0.9 (6/10) |
| dct16_2.0 + residual λ=0.5 nz_feat | +0.107 (0/10) | +2.7 (10/10) | +10.3 (10/10) | -0.281 (10/10) | +1.0 (10/10) | +2.6 (8/10) |
| dct16_2.0 + residual λ=0.05 fid | +0.057 (0/10) | -1.7 (0/10) | -1.5 (3/10) | -0.366 (10/10) | -1.9 (0/10) | -5.9 (0/10) |
| dct16_2.0 + residual λ=0.05 nz | +0.095 (0/10) | +1.1 (10/10) | +5.9 (10/10) | -0.331 (10/10) | +1.0 (10/10) | +1.9 (7/10) |
| dct16_2.0 + residual λ=0.05 nz_feat | +0.115 (0/10) | +1.3 (9/9) | +6.8 (10/10) | -0.320 (10/10) | +1.4 (10/10) | +3.4 (8/10) |
| dct32_2.0 + residual λ=0.5 fid | +0.071 (0/10) | -1.5 (0/10) | -0.8 (3/10) | -0.317 (10/10) | -3.1 (0/10) | -8.5 (0/10) |
| dct32_2.0 + residual λ=0.5 nz | +0.093 (0/10) | +1.4 (10/10) | +6.5 (10/10) | -0.304 (10/10) | +0.2 (5/10) | -0.3 (5/10) |
| dct32_2.0 + residual λ=0.5 nz_feat | +0.112 (0/10) | +1.5 (10/10) | +6.7 (10/10) | -0.303 (10/10) | +0.9 (10/10) | +1.4 (6/10) |
| dct32_2.0 + residual λ=0.05 fid | +0.058 (0/10) | -2.3 (0/9) | -3.6 (2/10) | -0.385 (10/10) | -2.2 (1/10) | -6.6 (0/10) |
| dct32_2.0 + residual λ=0.05 nz | +0.094 (0/10) | +0.6 (9/9) | +3.9 (9/10) | -0.353 (10/10) | +0.8 (10/10) | +1.2 (6/10) |
| dct32_2.0 + residual λ=0.05 nz_feat | +0.111 (0/10) | +1.1 (9/9) | +5.0 (9/10) | -0.344 (10/10) | +1.4 (10/10) | +2.7 (7/10) |

(n/N = subjects where the hybrid is better: lower MSE, higher NICE/clf.)

# VQ-VAE vs RQ-VAE, all subjects with the 5 shared configs

n = 10: sub-01, sub-02, sub-03, sub-04, sub-05, sub-06, sub-07, sub-08, sub-09, sub-10

| config | objective | bpp (fixed) | MSE | NICE@5 | lin@5 | clf@1 |
|---|---|---|---|---|---|---|
| VQ K256 | fid | 0.0162 | 0.820 | 8.4 | 8.0 | 3.4 |
| VQ K256 | nz | 0.0162 | 0.863 | 15.1 | 13.8 | 11.4 |
| VQ K256 | nz_feat | 0.0162 | 0.899 | 15.8 | 14.7 | 12.9 |
| RQ 16x2 | fid | 0.0162 | 0.825 | 8.3 | 7.7 | 3.1 |
| RQ 16x2 | nz | 0.0162 | 0.867 | 15.1 | 13.7 | 11.5 |
| RQ 16x2 | nz_feat | 0.0162 | 0.905 | 15.9 | 14.7 | 13.2 |
| VQ K4096 | fid | 0.0244 | 0.789 | 9.7 | 9.2 | 4.6 |
| VQ K4096 | nz | 0.0244 | 0.837 | 16.5 | 15.3 | 13.9 |
| VQ K4096 | nz_feat | 0.0244 | 0.878 | 17.2 | 16.5 | 16.1 |
| RQ 16x3 | fid | 0.0244 | 0.814 | 9.1 | 8.6 | 4.0 |
| RQ 16x3 | nz | 0.0244 | 0.861 | 16.3 | 15.3 | 13.9 |
| RQ 16x3 | nz_feat | 0.0244 | 0.896 | 17.5 | 16.5 | 16.0 |
| RQ 256x4 | fid | 0.0650 | 0.741 | 12.1 | 11.4 | 7.5 |
| RQ 256x4 | nz | 0.0650 | 0.791 | 18.8 | 18.1 | 20.6 |
| RQ 256x4 | nz_feat | 0.0650 | 0.828 | 19.6 | 19.3 | 23.8 |

Paired tests (Wilcoxon signed-rank over subjects, two-sided):

| comparison | objective | ΔNICE | Δlin | Δclf | NICE wins | p (NICE) |
|---|---|---|---|---|---|---|
| RQ 16x2 − VQ K256 | nz | -0.0 | -0.0 | +0.0 | 4/10 | 1.000 |
| RQ 16x2 − VQ K256 | nz_feat | +0.1 | +0.0 | +0.3 | 6/10 | 0.625 |
| RQ 16x2 − VQ K256 | fid | -0.2 | -0.2 | -0.2 | 4/10 | 0.275 |
| RQ 16x3 − VQ K4096 | nz | -0.1 | -0.0 | -0.1 | 3/10 | 0.492 |
| RQ 16x3 − VQ K4096 | nz_feat | +0.2 | -0.0 | -0.1 | 7/10 | 0.275 |
| RQ 16x3 − VQ K4096 | fid | -0.6 | -0.5 | -0.6 | 3/10 | 0.027 |
| nz − fid | VQ K256 | +6.6 | +5.8 | +8.1 | 10/10 | 0.002 |
| nz_feat − fid | VQ K256 | +7.4 | +6.7 | +9.5 | 10/10 | 0.002 |
| nz − fid | RQ 16x2 | +6.8 | +6.0 | +8.3 | 10/10 | 0.002 |
| nz_feat − fid | RQ 16x2 | +7.7 | +7.0 | +10.1 | 10/10 | 0.002 |
| nz − fid | VQ K4096 | +6.7 | +6.2 | +9.4 | 10/10 | 0.002 |
| nz_feat − fid | VQ K4096 | +7.5 | +7.3 | +11.5 | 10/10 | 0.002 |
| nz − fid | RQ 16x3 | +7.2 | +6.7 | +9.9 | 10/10 | 0.002 |
| nz_feat − fid | RQ 16x3 | +8.3 | +7.9 | +12.1 | 10/10 | 0.002 |
| nz − fid | RQ 256x4 | +6.6 | +6.7 | +13.2 | 10/10 | 0.002 |
| nz_feat − fid | RQ 256x4 | +7.5 | +7.9 | +16.3 | 10/10 | 0.002 |
