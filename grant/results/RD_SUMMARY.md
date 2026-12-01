# WS1+WS2: rate-retrieval sweep across THINGS-EEG subjects

Subjects: 4 (sub-01, sub-02, sub-03, sub-04); seeds per subject: sub-01:2, sub-02:1, sub-03:1, sub-04:1.
Rate grid lambda_rate = ['0.5', '0.15', '0.05', '0.015', '0.005', '0.0015', '0.0005']; protocol: fidelity warm start, then branch into fidelity-continued vs NeuroZip (task loss through the frozen attention judge), same init and steps. bpp = modeled bits per stored single-trial sample; ratio = 16 / bpp vs fp16.

## Uncompressed ceiling (mean ± sd over subjects)

| evaluator | single img top5 | avg80 img top5 | avg80 img top1 |
|---|---|---|---|
| attn | 22.2 ± 1.6 | 51.6 ± 2.1 | 20.8 ± 1.1 |
| nice | 20.4 ± 2.2 | 54.5 ± 7.8 | 21.8 ± 6.2 |
| lin | 16.6 ± 2.4 | 58.1 ± 5.3 | 25.8 ± 5.6 |
| held-out classifier (top1, 200-way) | 18.6 ± 3.9 | 94.0 ± 5.0 (avg of 20 unseen reps) | |

Chance: top5 2.5%, top1 0.5%. attn = training judge; nice/lin/classifier are independent evaluators (different architecture and seed, never in a codec loss).

## Matched bitrate: NeuroZip minus fidelity (percentage points)

Fidelity interpolated in log-bpp at NeuroZip's bpp, per subject (seeds averaged). CI = 95% bootstrap over subjects; p = Wilcoxon signed-rank; wins = subjects with Δ>0.

| lambda | NZ bpp | ratio | metric | fidelity | NeuroZip | Δ (95% CI) | wins | p |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.063 | 252× | single attn img_top5 | 10.3 | 20.8 | +10.5 (+9.2, +12.0) | 4/4 | 0.12 |
| 0.5 | 0.063 | 252× | single nice img_top5 | 12.1 | 17.7 | +5.6 (+5.3, +6.0) | 4/4 | 0.12 |
| 0.5 | 0.063 | 252× | single lin img_top5 | 11.1 | 17.2 | +6.1 (+5.4, +7.0) | 4/4 | 0.12 |
| 0.5 | 0.063 | 252× | single attn txt_top5 | 5.9 | 10.8 | +4.9 (+4.2, +6.1) | 4/4 | 0.12 |
| 0.5 | 0.063 | 252× | avg80 attn img_top5 | 23.9 | 32.8 | +8.9 (+7.1, +11.4) | 4/4 | 0.12 |
| 0.5 | 0.063 | 252× | holdout-clf single_unseen | 6.5 | 16.5 | +10.0 (+7.8, +11.7) | 4/4 | 0.12 |
| 0.5 | 0.064 | 250× | avg80_ct nice img_top5 | 43.6 | 52.8 | +9.2 (+2.8, +15.5) | 2/2 | 0.5 |
| 0.5 | 0.064 | 250× | avg4_ct nice img_top5 | 25.9 | 34.9 | +9.0 (+7.7, +10.4) | 2/2 | 0.5 |
| 0.15 | 0.110 | 145× | single attn img_top5 | 11.2 | 21.3 | +10.1 (+8.8, +11.4) | 4/4 | 0.12 |
| 0.15 | 0.110 | 145× | single nice img_top5 | 13.2 | 18.3 | +5.2 (+4.9, +5.4) | 4/4 | 0.12 |
| 0.15 | 0.110 | 145× | single lin img_top5 | 11.9 | 17.8 | +5.9 (+5.4, +6.5) | 4/4 | 0.12 |
| 0.15 | 0.110 | 145× | single attn txt_top5 | 6.3 | 11.1 | +4.8 (+4.1, +5.8) | 4/4 | 0.12 |
| 0.15 | 0.110 | 145× | avg80 attn img_top5 | 26.3 | 32.6 | +6.3 (+4.7, +7.8) | 4/4 | 0.12 |
| 0.15 | 0.110 | 145× | holdout-clf single_unseen | 7.7 | 18.6 | +10.8 (+8.5, +12.2) | 4/4 | 0.12 |
| 0.15 | 0.101 | 158× | avg80_ct nice img_top5 | 45.2 | 52.2 | +7.0 (+3.8, +10.3) | 2/2 | 0.5 |
| 0.15 | 0.101 | 158× | avg4_ct nice img_top5 | 27.8 | 35.6 | +7.8 (+6.4, +9.2) | 2/2 | 0.5 |
| 0.05 | 0.163 | 98× | single attn img_top5 | 11.4 | 21.5 | +10.2 (+8.8, +11.5) | 4/4 | 0.12 |
| 0.05 | 0.163 | 98× | single nice img_top5 | 13.2 | 18.5 | +5.3 (+4.9, +5.7) | 4/4 | 0.12 |
| 0.05 | 0.163 | 98× | single lin img_top5 | 12.0 | 17.9 | +5.9 (+5.6, +6.3) | 4/4 | 0.12 |
| 0.05 | 0.163 | 98× | single attn txt_top5 | 6.4 | 11.1 | +4.7 (+4.0, +5.9) | 4/4 | 0.12 |
| 0.05 | 0.163 | 98× | avg80 attn img_top5 | 26.7 | 32.1 | +5.4 (+2.5, +8.2) | 4/4 | 0.12 |
| 0.05 | 0.163 | 98× | holdout-clf single_unseen | 7.8 | 18.7 | +10.9 (+8.6, +12.5) | 4/4 | 0.12 |
| 0.05 | 0.157 | 102× | avg80_ct nice img_top5 | 46.2 | 55.0 | +8.8 (+6.2, +11.5) | 2/2 | 0.5 |
| 0.05 | 0.157 | 102× | avg4_ct nice img_top5 | 28.8 | 37.2 | +8.4 (+7.6, +9.2) | 2/2 | 0.5 |
| 0.015 | 0.218 | 74× | single attn img_top5 | 9.5 | 19.8 | +10.2 (+9.2, +11.3) | 2/2 | 0.5 |
| 0.015 | 0.218 | 74× | single nice img_top5 | 11.2 | 16.3 | +5.1 (+4.6, +5.6) | 2/2 | 0.5 |
| 0.015 | 0.218 | 74× | single lin img_top5 | 10.0 | 15.7 | +5.7 (+5.4, +6.0) | 2/2 | 0.5 |
| 0.015 | 0.218 | 74× | single attn txt_top5 | 5.3 | 9.8 | +4.5 (+4.5, +4.6) | 2/2 | 0.5 |
| 0.015 | 0.218 | 74× | avg80 attn img_top5 | 22.7 | 26.6 | +3.9 (+1.6, +6.3) | 2/2 | 0.5 |
| 0.015 | 0.218 | 74× | holdout-clf single_unseen | 5.1 | 14.7 | +9.6 (+7.6, +11.6) | 2/2 | 0.5 |

## Bits saved at equal retrieval (BD-rate style)

Mean over the shared metric range of log2(bpp_fidelity / bpp_NeuroZip) at equal metric; saving = 1 − 2^−Δ. Positive = NeuroZip needs fewer bits for the same retrieval.

| metric | mean log2 ratio (95% CI) | rate saving | subjects + | p |
|---|---|---|---|---|
| avg80 nice img_top5 | 1.59 (0.89, 2.30) | 67% | 2/2 | 0.5 |

## NeuroZip vs classical DCT transform coding

DCT curve = Pareto envelope over the (kept coefficients x step) grid: best metric achievable at <= each rate. Matched: DCT envelope interpolated in log-bpp at NZ's bpp. Bits saved: log2(bpp_DCT / bpp_NZ) at equal metric over the shared range.

| metric | NZ bpp | DCT @ NZ bpp | NeuroZip | Δ (95% CI) | wins | p | DCT bits needed for NZ's score (× NZ bpp) |
|---|---|---|---|---|---|---|---|
| single attn img_top5 | 0.063 | 8.3 | 20.8 | +12.5 (+11.8, +13.5) | 4/4 | 0.12 | 10.3× (1/4 subj reach) |
| single attn img_top5 | 0.110 | 10.5 | 21.3 | +10.9 (+9.8, +12.2) | 4/4 | 0.12 | never reached |
| single attn img_top5 | 0.163 | 14.0 | 21.5 | +7.6 (+6.2, +8.8) | 4/4 | 0.12 | never reached |
| single nice img_top5 | 0.063 | 11.4 | 17.7 | +6.4 (+5.4, +7.3) | 4/4 | 0.12 | 3.7× (4/4 subj reach) |
| single nice img_top5 | 0.110 | 15.0 | 18.3 | +3.4 (+2.6, +4.3) | 4/4 | 0.12 | 2.6× (3/4 subj reach) |
| single nice img_top5 | 0.163 | 16.4 | 18.5 | +2.1 (+1.5, +2.7) | 4/4 | 0.12 | 1.9× (4/4 subj reach) |
| single lin img_top5 | 0.063 | 9.7 | 17.2 | +7.5 (+6.3, +8.4) | 4/4 | 0.12 | 5.6× (1/4 subj reach) |
| single lin img_top5 | 0.110 | 12.4 | 17.8 | +5.4 (+4.2, +6.7) | 4/4 | 0.12 | never reached |
| single lin img_top5 | 0.163 | 13.6 | 17.9 | +4.3 (+3.3, +5.4) | 4/4 | 0.12 | never reached |
| single attn txt_top5 | 0.063 | 5.5 | 10.8 | +5.3 (+4.7, +6.3) | 4/4 | 0.12 | 8.1× (3/4 subj reach) |
| single attn txt_top5 | 0.110 | 6.4 | 11.1 | +4.7 (+4.1, +5.9) | 4/4 | 0.12 | never reached |
| single attn txt_top5 | 0.163 | 7.9 | 11.1 | +3.2 (+2.6, +4.0) | 4/4 | 0.12 | never reached |
| holdout-clf single_unseen | 0.063 | 5.4 | 16.5 | +11.1 (+8.1, +13.6) | 4/4 | 0.12 | 5.8× (3/4 subj reach) |
| holdout-clf single_unseen | 0.110 | 7.2 | 18.6 | +11.3 (+7.7, +13.7) | 4/4 | 0.12 | 2.3× (1/4 subj reach) |
| holdout-clf single_unseen | 0.163 | 10.7 | 18.7 | +8.0 (+4.9, +10.5) | 4/4 | 0.12 | 2.5× (1/4 subj reach) |
| avg80_ct attn img_top5 | 0.064 | 16.5 | 49.0 | +32.5 (+29.9, +35.0) | 2/2 | 0.5 | 4.2× (2/2 subj reach) |
| avg80_ct attn img_top5 | 0.101 | 21.5 | 49.8 | +28.2 (+27.9, +28.5) | 2/2 | 0.5 | 2.7× (2/2 subj reach) |
| avg80_ct attn img_top5 | 0.157 | 32.5 | 49.8 | +17.3 (+7.0, +27.5) | 2/2 | 0.5 | 2.6× (2/2 subj reach) |
| avg80_ct nice img_top5 | 0.064 | 49.1 | 52.8 | +3.6 (+2.1, +5.1) | 2/2 | 0.5 | 1.5× (2/2 subj reach) |
| avg80_ct nice img_top5 | 0.101 | 53.7 | 52.2 | -1.4 (-2.3, -0.6) | 0/2 | 0.5 | 0.8× (2/2 subj reach) |
| avg80_ct nice img_top5 | 0.157 | 59.2 | 55.0 | -4.2 (-5.5, -3.0) | 0/2 | 0.5 | 0.7× (2/2 subj reach) |
| avg4_ct nice img_top5 | 0.064 | 26.5 | 34.9 | +8.4 (+7.4, +9.5) | 2/2 | 0.5 | 2.4× (2/2 subj reach) |
| avg4_ct nice img_top5 | 0.101 | 31.2 | 35.6 | +4.4 (+3.3, +5.4) | 2/2 | 0.5 | 1.7× (2/2 subj reach) |
| avg4_ct nice img_top5 | 0.157 | 34.9 | 37.2 | +2.3 (+1.2, +3.4) | 2/2 | 0.5 | 1.3× (2/2 subj reach) |
| avg4_ct lin img_top5 | 0.064 | 21.0 | 32.2 | +11.2 (+11.1, +11.2) | 2/2 | 0.5 | 2.9× (2/2 subj reach) |
| avg4_ct lin img_top5 | 0.101 | 24.9 | 33.9 | +9.0 (+8.5, +9.5) | 2/2 | 0.5 | 2.3× (2/2 subj reach) |
| avg4_ct lin img_top5 | 0.157 | 29.1 | 34.6 | +5.5 (+3.3, +7.7) | 2/2 | 0.5 | 1.7× (2/2 subj reach) |

## Does fidelity ever catch up? (max over the whole fidelity sweep vs NZ's cheapest point)

| metric | NZ @ lowest rate (bpp) | best fidelity at any rate (its bpp) | best DCT (its bpp) | subjects NZ-low ≥ fid-best |
|---|---|---|---|---|
| single attn img_top5 | 20.8 (0.063) | 11.6 (0.201) | 20.4 (0.513) | 4/4 |
| single nice img_top5 | 17.7 (0.063) | 13.5 (0.173) | 18.8 (0.448) | 4/4 |
| single lin img_top5 | 17.2 (0.063) | 12.3 (0.216) | 16.6 (0.448) | 4/4 |
| holdout-clf single_unseen | 16.5 (0.063) | 8.5 (0.149) | 17.6 (0.513) | 4/4 |

## Reconstruction cost (single-trial MSE on z-scored EEG, R² = 1 − MSE/var)

| lambda | fid bpp | NZ bpp | fid MSE | NZ MSE | NZ/fid MSE | fid R² | NZ R² |
|---|---|---|---|---|---|---|---|
| 0.5 | 0.050 | 0.067 | 0.765 | 0.806 | 1.053 | 0.276 | 0.238 |
| 0.15 | 0.095 | 0.116 | 0.708 | 0.767 | 1.083 | 0.329 | 0.274 |
| 0.05 | 0.145 | 0.169 | 0.695 | 0.746 | 1.073 | 0.341 | 0.293 |
| 0.015 | 0.210 | 0.220 | 0.739 | 0.806 | 1.090 | 0.340 | 0.280 |
| 0.005 | 0.226 | 0.235 | 0.702 | 0.769 | 1.096 | 0.336 | 0.273 |
| 0.0015 | 0.235 | 0.239 | 0.758 | 0.819 | 1.081 | 0.324 | 0.269 |
| 0.0005 | 0.239 | 0.245 | 0.757 | 0.820 | 1.084 | 0.324 | 0.268 |

## Where is the preserved signal? (10,000-permutation tests per subject)

Statistic: mean log(err_NZ / err_fid) on the set minus on the rest (negative = NeuroZip reconstructs the set relatively better). Spatial set = 13 occipito-parietal channels; temporal set = N170 window 150–200 ms. One-sided p vs random sets of equal size. Combined across subjects with Fisher's method.

| lambda | view | spatial stat (mean) | subjects p<0.05 | Fisher p | N170 stat | subjects p<0.05 | Fisher p |
|---|---|---|---|---|---|---|---|
| 0.5 | avg80 | -0.018 | 1/4 | 0.058 | +0.002 | 0/4 | 0.73 |
| 0.5 | single | -0.142 | 4/4 | 6.1e-12 | | | |
| 0.15 | avg80 | +0.099 | 0/4 | 0.9 | +0.012 | 1/4 | 0.39 |
| 0.15 | single | -0.148 | 4/4 | 5.6e-11 | | | |
| 0.05 | avg80 | +0.116 | 0/4 | 0.81 | +0.025 | 0/4 | 0.83 |
| 0.05 | single | -0.150 | 4/4 | 2e-11 | | | |
| 0.015 | avg80 | -0.004 | 0/2 | 0.58 | +0.099 | 0/2 | 0.99 |
| 0.015 | single | -0.144 | 2/2 | 5.5e-07 | | | |
| 0.005 | avg80 | +0.157 | 0/4 | 0.84 | +0.007 | 0/4 | 0.72 |
| 0.005 | single | -0.166 | 4/4 | 1e-11 | | | |
| 0.0015 | avg80 | -0.123 | 1/2 | 0.061 | +0.138 | 0/2 | 0.92 |
| 0.0015 | single | -0.147 | 2/2 | 5.5e-07 | | | |
| 0.0005 | avg80 | -0.062 | 0/2 | 0.26 | +0.202 | 0/2 | 1 |
| 0.0005 | single | -0.113 | 2/2 | 5.6e-06 | | | |
