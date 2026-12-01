# WS1+WS2: rate-retrieval sweep across THINGS-EEG subjects

Subjects: 10 (sub-01, sub-02, sub-03, sub-04, sub-05, sub-06, sub-07, sub-08, sub-09, sub-10); seeds per subject: sub-01:2, sub-02:1, sub-03:1, sub-04:1, sub-05:1, sub-06:1, sub-07:1, sub-08:1, sub-09:1, sub-10:1.
Rate grid lambda_rate = ['0.5', '0.15', '0.05', '0.005']; protocol: fidelity warm start, then branch into fidelity-continued vs NeuroZip (task loss through the frozen attention judge), same init and steps. bpp = modeled bits per stored single-trial sample; ratio = 16 / bpp vs fp16.

## Uncompressed ceiling (mean ± sd over subjects)

| evaluator | single img top5 | avg80 img top5 | avg80 img top1 |
|---|---|---|---|
| attn | 23.0 ± 3.7 | 49.5 ± 5.2 | 19.5 ± 3.6 |
| nice | 21.6 ± 3.7 | 55.5 ± 8.2 | 21.4 ± 6.2 |
| lin | 17.0 ± 3.2 | 58.2 ± 7.3 | 25.9 ± 6.4 |
| held-out classifier (top1, 200-way) | 22.9 ± 9.6 | 95.1 ± 5.2 (avg of 20 unseen reps) | |

Chance: top5 2.5%, top1 0.5%. attn = training judge; nice/lin/classifier are independent evaluators (different architecture and seed, never in a codec loss).

## Matched bitrate: NeuroZip minus fidelity (percentage points)

Fidelity interpolated in log-bpp at NeuroZip's bpp, per subject (seeds averaged). CI = 95% bootstrap over subjects; p = Wilcoxon signed-rank; wins = subjects with Δ>0.

| lambda | NZ bpp | ratio | metric | fidelity | NeuroZip | Δ (95% CI) | wins | p |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.070 | 228× | single attn img_top5 | 11.5 | 22.5 | +10.9 (+9.9, +11.9) | 10/10 | 0.002 |
| 0.5 | 0.070 | 228× | single nice img_top5 | 13.1 | 19.0 | +5.9 (+5.5, +6.2) | 10/10 | 0.002 |
| 0.5 | 0.070 | 228× | single lin img_top5 | 12.3 | 18.5 | +6.2 (+5.7, +6.7) | 10/10 | 0.002 |
| 0.5 | 0.070 | 228× | single attn txt_top5 | 6.4 | 11.5 | +5.0 (+4.2, +5.8) | 10/10 | 0.002 |
| 0.5 | 0.070 | 228× | avg80 attn img_top5 | 24.3 | 36.2 | +11.8 (+9.9, +13.9) | 10/10 | 0.002 |
| 0.5 | 0.070 | 228× | holdout-clf single_unseen | 9.3 | 21.1 | +11.8 (+9.7, +14.0) | 10/10 | 0.002 |
| 0.5 | 0.070 | 230× | avg80_ct nice img_top5 | 35.0 | 46.8 | +11.7 (+8.8, +14.4) | 10/10 | 0.002 |
| 0.5 | 0.070 | 230× | avg4_ct nice img_top5 | 22.7 | 32.7 | +10.0 (+9.1, +10.9) | 10/10 | 0.002 |
| 0.15 | 0.114 | 140× | single attn img_top5 | 12.5 | 22.7 | +10.2 (+9.2, +11.2) | 10/10 | 0.002 |
| 0.15 | 0.114 | 140× | single nice img_top5 | 14.0 | 19.4 | +5.4 (+5.0, +5.7) | 10/10 | 0.002 |
| 0.15 | 0.114 | 140× | single lin img_top5 | 13.1 | 18.8 | +5.8 (+5.2, +6.2) | 10/10 | 0.002 |
| 0.15 | 0.114 | 140× | single attn txt_top5 | 6.8 | 11.7 | +4.9 (+4.1, +5.6) | 10/10 | 0.002 |
| 0.15 | 0.114 | 140× | avg80 attn img_top5 | 25.8 | 35.7 | +9.9 (+7.6, +12.1) | 10/10 | 0.002 |
| 0.15 | 0.114 | 140× | holdout-clf single_unseen | 10.8 | 22.2 | +11.5 (+9.4, +13.6) | 10/10 | 0.002 |
| 0.15 | 0.114 | 141× | avg80_ct nice img_top5 | 37.9 | 48.2 | +10.3 (+8.4, +12.1) | 10/10 | 0.002 |
| 0.15 | 0.114 | 141× | avg4_ct nice img_top5 | 24.5 | 33.6 | +9.1 (+8.3, +9.9) | 10/10 | 0.002 |
| 0.05 | 0.169 | 95× | single attn img_top5 | 12.8 | 22.8 | +10.1 (+9.0, +11.1) | 10/10 | 0.002 |
| 0.05 | 0.169 | 95× | single nice img_top5 | 14.2 | 19.6 | +5.4 (+4.9, +5.8) | 10/10 | 0.002 |
| 0.05 | 0.169 | 95× | single lin img_top5 | 13.2 | 19.0 | +5.7 (+5.1, +6.2) | 10/10 | 0.002 |
| 0.05 | 0.169 | 95× | single attn txt_top5 | 7.0 | 11.8 | +4.9 (+4.1, +5.6) | 10/10 | 0.002 |
| 0.05 | 0.169 | 95× | avg80 attn img_top5 | 26.1 | 34.9 | +8.8 (+6.3, +11.3) | 10/10 | 0.002 |
| 0.05 | 0.169 | 95× | holdout-clf single_unseen | 10.9 | 22.5 | +11.6 (+9.4, +13.8) | 10/10 | 0.002 |
| 0.05 | 0.169 | 95× | avg80_ct nice img_top5 | 38.2 | 48.7 | +10.4 (+9.0, +11.7) | 10/10 | 0.002 |
| 0.05 | 0.169 | 95× | avg4_ct nice img_top5 | 24.8 | 34.1 | +9.3 (+8.6, +10.0) | 10/10 | 0.002 |

## Bits saved at equal retrieval (BD-rate style)

Mean over the shared metric range of log2(bpp_fidelity / bpp_NeuroZip) at equal metric; saving = 1 − 2^−Δ. Positive = NeuroZip needs fewer bits for the same retrieval.

| metric | mean log2 ratio (95% CI) | rate saving | subjects + | p |
|---|---|---|---|---|

## NeuroZip vs classical DCT transform coding

DCT curve = Pareto envelope over the (kept coefficients x step) grid: best metric achievable at <= each rate. Matched: DCT envelope interpolated in log-bpp at NZ's bpp. Bits saved: log2(bpp_DCT / bpp_NZ) at equal metric over the shared range.

| metric | NZ bpp | DCT @ NZ bpp | NeuroZip | Δ (95% CI) | wins | p | DCT bits needed for NZ's score (× NZ bpp) |
|---|---|---|---|---|---|---|---|
| single attn img_top5 | 0.070 | 9.3 | 22.5 | +13.2 (+11.8, +14.7) | 10/10 | 0.002 | 7.0× (1/10 subj reach) |
| single attn img_top5 | 0.114 | 11.5 | 22.7 | +11.2 (+9.9, +12.6) | 10/10 | 0.002 | never reached |
| single attn img_top5 | 0.169 | 14.9 | 22.8 | +7.9 (+6.9, +9.0) | 10/10 | 0.002 | never reached |
| single nice img_top5 | 0.070 | 12.9 | 19.0 | +6.1 (+5.3, +6.9) | 10/10 | 0.002 | 3.4× (10/10 subj reach) |
| single nice img_top5 | 0.114 | 15.7 | 19.4 | +3.6 (+2.7, +4.5) | 10/10 | 0.002 | 2.5× (10/10 subj reach) |
| single nice img_top5 | 0.169 | 17.4 | 19.6 | +2.2 (+1.7, +2.7) | 10/10 | 0.002 | 2.0× (10/10 subj reach) |
| single lin img_top5 | 0.070 | 11.1 | 18.5 | +7.4 (+6.5, +8.3) | 10/10 | 0.002 | 6.0× (2/10 subj reach) |
| single lin img_top5 | 0.114 | 13.4 | 18.8 | +5.5 (+4.6, +6.3) | 10/10 | 0.002 | 4.3× (1/10 subj reach) |
| single lin img_top5 | 0.169 | 14.9 | 19.0 | +4.1 (+3.4, +4.8) | 10/10 | 0.002 | never reached |
| single attn txt_top5 | 0.070 | 5.9 | 11.5 | +5.5 (+4.7, +6.5) | 10/10 | 0.002 | 7.2× (3/10 subj reach) |
| single attn txt_top5 | 0.114 | 6.8 | 11.7 | +4.9 (+4.2, +5.8) | 10/10 | 0.002 | 3.9× (1/10 subj reach) |
| single attn txt_top5 | 0.169 | 8.2 | 11.8 | +3.6 (+3.0, +4.4) | 10/10 | 0.002 | 2.6× (1/10 subj reach) |
| holdout-clf single_unseen | 0.070 | 6.7 | 21.1 | +14.4 (+10.9, +18.7) | 10/10 | 0.002 | 5.9× (9/10 subj reach) |
| holdout-clf single_unseen | 0.114 | 9.8 | 22.2 | +12.4 (+9.9, +14.8) | 10/10 | 0.002 | 3.9× (5/10 subj reach) |
| holdout-clf single_unseen | 0.169 | 13.9 | 22.5 | +8.6 (+6.7, +10.7) | 10/10 | 0.002 | 2.8× (5/10 subj reach) |
| avg80_ct attn img_top5 | 0.070 | 19.3 | 47.7 | +28.5 (+24.9, +32.4) | 10/10 | 0.002 | 4.2× (7/10 subj reach) |
| avg80_ct attn img_top5 | 0.114 | 25.1 | 48.8 | +23.7 (+18.5, +28.4) | 10/10 | 0.002 | 3.0× (8/10 subj reach) |
| avg80_ct attn img_top5 | 0.169 | 35.6 | 47.8 | +12.1 (+7.7, +17.4) | 10/10 | 0.002 | 2.1× (9/10 subj reach) |
| avg80_ct nice img_top5 | 0.070 | 44.2 | 46.8 | +2.6 (+0.1, +4.9) | 8/10 | 0.064 | 1.4× (10/10 subj reach) |
| avg80_ct nice img_top5 | 0.114 | 47.8 | 48.2 | +0.4 (-2.1, +3.3) | 3/10 | 0.92 | 1.0× (10/10 subj reach) |
| avg80_ct nice img_top5 | 0.169 | 53.5 | 48.7 | -4.8 (-6.4, -3.3) | 0/10 | 0.002 | 0.7× (10/10 subj reach) |
| avg4_ct nice img_top5 | 0.070 | 25.0 | 32.7 | +7.7 (+6.6, +9.0) | 10/10 | 0.002 | 2.5× (10/10 subj reach) |
| avg4_ct nice img_top5 | 0.114 | 29.5 | 33.6 | +4.1 (+2.8, +5.5) | 10/10 | 0.002 | 1.7× (10/10 subj reach) |
| avg4_ct nice img_top5 | 0.169 | 32.8 | 34.1 | +1.3 (+0.7, +2.0) | 9/10 | 0.0039 | 1.2× (10/10 subj reach) |
| avg4_ct lin img_top5 | 0.070 | 20.5 | 30.3 | +9.8 (+8.0, +11.4) | 10/10 | 0.002 | 2.7× (9/10 subj reach) |
| avg4_ct lin img_top5 | 0.114 | 24.2 | 31.4 | +7.2 (+5.6, +8.6) | 10/10 | 0.002 | 2.0× (9/10 subj reach) |
| avg4_ct lin img_top5 | 0.169 | 28.6 | 31.9 | +3.2 (+2.0, +4.6) | 9/10 | 0.0039 | 1.5× (9/10 subj reach) |

## Does fidelity ever catch up? (max over the whole fidelity sweep vs NZ's cheapest point)

| metric | NZ @ lowest rate (bpp) | best fidelity at any rate (its bpp) | best DCT (its bpp) | subjects NZ-low ≥ fid-best |
|---|---|---|---|---|
| single attn img_top5 | 22.5 (0.070) | 12.9 (0.164) | 21.3 (0.521) | 10/10 |
| single nice img_top5 | 19.0 (0.070) | 14.4 (0.159) | 20.0 (0.495) | 10/10 |
| single lin img_top5 | 18.5 (0.070) | 13.4 (0.173) | 17.8 (0.468) | 10/10 |
| holdout-clf single_unseen | 21.1 (0.070) | 11.4 (0.153) | 22.3 (0.521) | 10/10 |

## Reconstruction cost (single-trial MSE on z-scored EEG, R² = 1 − MSE/var)

| lambda | fid bpp | NZ bpp | fid MSE | NZ MSE | NZ/fid MSE | fid R² | NZ R² |
|---|---|---|---|---|---|---|---|
| 0.5 | 0.054 | 0.071 | 0.724 | 0.763 | 1.054 | 0.266 | 0.228 |
| 0.15 | 0.095 | 0.116 | 0.685 | 0.735 | 1.073 | 0.305 | 0.255 |
| 0.05 | 0.150 | 0.171 | 0.670 | 0.723 | 1.079 | 0.321 | 0.268 |
| 0.005 | 0.226 | 0.234 | 0.681 | 0.734 | 1.078 | 0.311 | 0.258 |

## Where is the preserved signal? (10,000-permutation tests per subject)

Statistic: mean log(err_NZ / err_fid) on the set minus on the rest (negative = NeuroZip reconstructs the set relatively better). Spatial set = 13 occipito-parietal channels; temporal set = N170 window 150–200 ms. One-sided p vs random sets of equal size. Combined across subjects with Fisher's method.

| lambda | view | spatial stat (mean) | subjects p<0.05 | Fisher p | N170 stat | subjects p<0.05 | Fisher p |
|---|---|---|---|---|---|---|---|
| 0.5 | avg80 | +0.047 | 1/10 | 0.73 | +0.043 | 0/10 | 0.94 |
| 0.5 | single | -0.144 | 10/10 | 2.6e-27 | | | |
| 0.15 | avg80 | +0.037 | 0/10 | 0.61 | +0.024 | 1/10 | 0.51 |
| 0.15 | single | -0.154 | 10/10 | 8.4e-27 | | | |
| 0.05 | avg80 | +0.125 | 0/10 | 0.95 | +0.049 | 0/10 | 0.97 |
| 0.05 | single | -0.152 | 10/10 | 4.1e-26 | | | |
| 0.005 | avg80 | +0.138 | 1/10 | 0.94 | +0.024 | 0/10 | 0.73 |
| 0.005 | single | -0.155 | 10/10 | 3.4e-26 | | | |
