# WS1+WS2: rate-retrieval sweep across THINGS-EEG subjects

Subjects: 10 (sub-01, sub-02, sub-03, sub-04, sub-05, sub-06, sub-07, sub-08, sub-09, sub-10); seeds per subject: sub-01:3, sub-02:3, sub-03:3, sub-04:3, sub-05:3, sub-06:2, sub-07:2, sub-08:2, sub-09:2, sub-10:2.
Rate grid lambda_rate = ['0.5', '0.15', '0.05', '0.005']; protocol: fidelity warm start, then branch into fidelity-continued vs NeuroZip (task loss through the frozen attention judge), same init and steps. bpp = modeled bits per stored single-trial sample; ratio = 16 / bpp vs fp16.

## Uncompressed ceiling (mean ± sd over subjects)

| evaluator | single img top5 | avg80 img top5 | avg80 img top1 |
|---|---|---|---|
| attn | 22.9 ± 3.6 | 50.6 ± 4.9 | 19.5 ± 3.3 |
| nice | 21.9 ± 3.7 | 55.7 ± 7.4 | 21.5 ± 5.6 |
| lin | 16.9 ± 3.3 | 57.9 ± 7.5 | 26.1 ± 6.0 |
| held-out classifier (top1, 200-way) | 20.0 ± 10.9 | 84.1 ± 15.4 (avg of 20 unseen reps) | |

Chance: top5 2.5%, top1 0.5%. attn = training judge; nice/lin/classifier are independent evaluators (different architecture and seed, never in a codec loss).

## Matched bitrate: NeuroZip minus fidelity (percentage points)

Fidelity interpolated in log-bpp at NeuroZip's bpp, per subject (seeds averaged). CI = 95% bootstrap over subjects; p = Wilcoxon signed-rank; wins = subjects with Δ>0.

| lambda | NZ bpp | ratio | metric | fidelity | NeuroZip | Δ (95% CI) | wins | p |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.069 | 231× | single attn img_top5 | 11.7 | 22.1 | +10.4 (+9.5, +11.3) | 10/10 | 0.002 |
| 0.5 | 0.069 | 231× | single nice img_top5 | 13.2 | 19.2 | +5.9 (+5.5, +6.3) | 10/10 | 0.002 |
| 0.5 | 0.069 | 231× | single lin img_top5 | 12.4 | 18.5 | +6.0 (+5.5, +6.5) | 10/10 | 0.002 |
| 0.5 | 0.069 | 231× | single attn txt_top5 | 6.5 | 11.4 | +4.9 (+4.2, +5.6) | 10/10 | 0.002 |
| 0.5 | 0.069 | 231× | avg80 attn img_top5 | 24.7 | 35.4 | +10.7 (+8.6, +12.7) | 10/10 | 0.002 |
| 0.5 | 0.069 | 231× | holdout-clf single_unseen | 8.7 | 18.4 | +9.7 (+7.3, +12.3) | 10/10 | 0.002 |
| 0.5 | 0.069 | 231× | avg80_ct nice img_top5 | 35.0 | 46.5 | +11.4 (+9.1, +13.6) | 10/10 | 0.002 |
| 0.5 | 0.069 | 231× | avg4_ct nice img_top5 | 22.9 | 32.9 | +10.0 (+9.1, +10.9) | 10/10 | 0.002 |
| 0.15 | 0.116 | 138× | single attn img_top5 | 12.7 | 22.5 | +9.8 (+8.9, +10.6) | 10/10 | 0.002 |
| 0.15 | 0.116 | 138× | single nice img_top5 | 14.1 | 19.6 | +5.5 (+5.1, +5.8) | 10/10 | 0.002 |
| 0.15 | 0.116 | 138× | single lin img_top5 | 13.2 | 18.9 | +5.7 (+5.2, +6.1) | 10/10 | 0.002 |
| 0.15 | 0.116 | 138× | single attn txt_top5 | 6.9 | 11.7 | +4.8 (+4.0, +5.5) | 10/10 | 0.002 |
| 0.15 | 0.116 | 138× | avg80 attn img_top5 | 26.3 | 35.8 | +9.4 (+7.4, +11.4) | 10/10 | 0.002 |
| 0.15 | 0.116 | 138× | holdout-clf single_unseen | 9.9 | 19.5 | +9.6 (+7.2, +12.3) | 10/10 | 0.002 |
| 0.15 | 0.116 | 138× | avg80_ct nice img_top5 | 37.7 | 48.0 | +10.3 (+8.2, +12.1) | 10/10 | 0.002 |
| 0.15 | 0.116 | 138× | avg4_ct nice img_top5 | 24.7 | 34.0 | +9.3 (+8.5, +10.1) | 10/10 | 0.002 |
| 0.05 | 0.171 | 93× | single attn img_top5 | 13.0 | 22.6 | +9.7 (+8.8, +10.6) | 10/10 | 0.002 |
| 0.05 | 0.171 | 93× | single nice img_top5 | 14.3 | 19.8 | +5.5 (+5.0, +5.9) | 10/10 | 0.002 |
| 0.05 | 0.171 | 93× | single lin img_top5 | 13.4 | 19.0 | +5.6 (+5.1, +6.0) | 10/10 | 0.002 |
| 0.05 | 0.171 | 93× | single attn txt_top5 | 7.0 | 11.8 | +4.7 (+4.0, +5.4) | 10/10 | 0.002 |
| 0.05 | 0.171 | 93× | avg80 attn img_top5 | 26.5 | 35.2 | +8.7 (+6.2, +11.4) | 10/10 | 0.002 |
| 0.05 | 0.171 | 93× | holdout-clf single_unseen | 10.1 | 19.7 | +9.6 (+7.1, +12.2) | 10/10 | 0.002 |
| 0.05 | 0.171 | 93× | avg80_ct nice img_top5 | 38.2 | 48.6 | +10.4 (+8.8, +12.0) | 10/10 | 0.002 |
| 0.05 | 0.171 | 93× | avg4_ct nice img_top5 | 25.0 | 34.3 | +9.2 (+8.4, +10.2) | 10/10 | 0.002 |

## Bits saved at equal retrieval (BD-rate style)

Mean over the shared metric range of log2(bpp_fidelity / bpp_NeuroZip) at equal metric; saving = 1 − 2^−Δ. Positive = NeuroZip needs fewer bits for the same retrieval.

| metric | mean log2 ratio (95% CI) | rate saving | subjects + | p |
|---|---|---|---|---|
| avg80 attn img_top5 | -0.29 (-0.83, 0.24) | -22% | 1/2 | 1 |
| holdout-clf avg_unseen | -0.03 (-0.51, 0.28) | -2% | 2/3 | 1 |

## NeuroZip vs classical DCT transform coding

DCT curve = Pareto envelope over the (kept coefficients x step) grid: best metric achievable at <= each rate. Matched: DCT envelope interpolated in log-bpp at NZ's bpp. Bits saved: log2(bpp_DCT / bpp_NZ) at equal metric over the shared range.

| metric | NZ bpp | DCT @ NZ bpp | NeuroZip | Δ (95% CI) | wins | p | DCT bits needed for NZ's score (× NZ bpp) |
|---|---|---|---|---|---|---|---|
| single attn img_top5 | 0.069 | 9.1 | 22.1 | +13.0 (+11.6, +14.5) | 10/10 | 0.002 | 7.4× (4/10 subj reach) |
| single attn img_top5 | 0.116 | 11.5 | 22.5 | +11.0 (+9.8, +12.4) | 10/10 | 0.002 | never reached |
| single attn img_top5 | 0.171 | 15.1 | 22.6 | +7.6 (+6.7, +8.6) | 10/10 | 0.002 | never reached |
| single nice img_top5 | 0.069 | 12.8 | 19.2 | +6.3 (+5.6, +7.2) | 10/10 | 0.002 | 3.5× (10/10 subj reach) |
| single nice img_top5 | 0.116 | 15.8 | 19.6 | +3.8 (+2.9, +4.7) | 10/10 | 0.002 | 2.5× (10/10 subj reach) |
| single nice img_top5 | 0.171 | 17.4 | 19.8 | +2.4 (+1.9, +2.9) | 10/10 | 0.002 | 1.8× (10/10 subj reach) |
| single lin img_top5 | 0.069 | 11.1 | 18.5 | +7.4 (+6.5, +8.2) | 10/10 | 0.002 | 7.1× (3/10 subj reach) |
| single lin img_top5 | 0.116 | 13.5 | 18.9 | +5.4 (+4.5, +6.2) | 10/10 | 0.002 | 4.3× (1/10 subj reach) |
| single lin img_top5 | 0.171 | 14.9 | 19.0 | +4.0 (+3.4, +4.6) | 10/10 | 0.002 | 3.0× (1/10 subj reach) |
| single attn txt_top5 | 0.069 | 5.8 | 11.4 | +5.6 (+4.8, +6.5) | 10/10 | 0.002 | 7.7× (5/10 subj reach) |
| single attn txt_top5 | 0.116 | 6.8 | 11.7 | +5.0 (+4.2, +5.8) | 10/10 | 0.002 | 4.4× (4/10 subj reach) |
| single attn txt_top5 | 0.171 | 8.2 | 11.8 | +3.5 (+2.9, +4.3) | 10/10 | 0.002 | 2.9× (2/10 subj reach) |
| holdout-clf single_unseen | 0.069 | 6.1 | 18.4 | +12.3 (+8.6, +16.6) | 10/10 | 0.002 | 5.6× (10/10 subj reach) |
| holdout-clf single_unseen | 0.116 | 9.2 | 19.5 | +10.4 (+7.9, +13.0) | 10/10 | 0.002 | 3.6× (7/10 subj reach) |
| holdout-clf single_unseen | 0.171 | 12.5 | 19.7 | +7.1 (+5.2, +9.4) | 10/10 | 0.002 | 2.6× (7/10 subj reach) |
| avg80_ct attn img_top5 | 0.069 | 18.5 | 47.7 | +29.3 (+26.0, +33.0) | 10/10 | 0.002 | 4.0× (10/10 subj reach) |
| avg80_ct attn img_top5 | 0.116 | 26.0 | 48.9 | +22.9 (+18.1, +27.2) | 10/10 | 0.002 | 2.6× (10/10 subj reach) |
| avg80_ct attn img_top5 | 0.171 | 38.3 | 49.2 | +10.9 (+8.4, +14.8) | 10/10 | 0.002 | 2.0× (9/10 subj reach) |
| avg80_ct nice img_top5 | 0.069 | 43.3 | 46.5 | +3.1 (+1.3, +5.1) | 8/10 | 0.014 | 1.5× (10/10 subj reach) |
| avg80_ct nice img_top5 | 0.116 | 47.4 | 48.0 | +0.7 (-1.8, +3.7) | 3/10 | 1 | 1.0× (10/10 subj reach) |
| avg80_ct nice img_top5 | 0.171 | 53.4 | 48.6 | -4.8 (-5.9, -3.5) | 0/10 | 0.002 | 0.7× (10/10 subj reach) |
| avg4_ct nice img_top5 | 0.069 | 24.8 | 32.9 | +8.0 (+6.8, +9.6) | 10/10 | 0.002 | 2.5× (10/10 subj reach) |
| avg4_ct nice img_top5 | 0.116 | 29.7 | 34.0 | +4.3 (+3.0, +6.0) | 10/10 | 0.002 | 1.7× (10/10 subj reach) |
| avg4_ct nice img_top5 | 0.171 | 32.9 | 34.3 | +1.4 (+0.9, +2.0) | 10/10 | 0.002 | 1.2× (10/10 subj reach) |
| avg4_ct lin img_top5 | 0.069 | 20.4 | 30.2 | +9.8 (+8.1, +11.3) | 10/10 | 0.002 | 2.9× (10/10 subj reach) |
| avg4_ct lin img_top5 | 0.116 | 24.4 | 31.5 | +7.0 (+5.5, +8.5) | 10/10 | 0.002 | 2.1× (9/10 subj reach) |
| avg4_ct lin img_top5 | 0.171 | 28.8 | 31.9 | +3.0 (+2.1, +4.1) | 10/10 | 0.002 | 1.4× (9/10 subj reach) |

## Does fidelity ever catch up? (max over the whole fidelity sweep vs NZ's cheapest point)

| metric | NZ @ lowest rate (bpp) | best fidelity at any rate (its bpp) | best DCT (its bpp) | subjects NZ-low ≥ fid-best |
|---|---|---|---|---|
| single attn img_top5 | 22.1 (0.069) | 13.1 (0.165) | 21.3 (0.520) | 10/10 |
| single nice img_top5 | 19.2 (0.069) | 14.5 (0.151) | 20.2 (0.512) | 10/10 |
| single lin img_top5 | 18.5 (0.069) | 13.6 (0.162) | 17.7 (0.468) | 10/10 |
| holdout-clf single_unseen | 18.4 (0.069) | 10.5 (0.161) | 19.2 (0.512) | 10/10 |

## Reconstruction cost (single-trial MSE on z-scored EEG, R² = 1 − MSE/var)

| lambda | fid bpp | NZ bpp | fid MSE | NZ MSE | NZ/fid MSE | fid R² | NZ R² |
|---|---|---|---|---|---|---|---|
| 0.5 | 0.051 | 0.068 | 0.717 | 0.755 | 1.053 | 0.264 | 0.226 |
| 0.15 | 0.094 | 0.114 | 0.674 | 0.722 | 1.071 | 0.309 | 0.260 |
| 0.05 | 0.149 | 0.170 | 0.659 | 0.711 | 1.078 | 0.325 | 0.272 |
| 0.005 | 0.226 | 0.234 | 0.670 | 0.724 | 1.081 | 0.314 | 0.259 |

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
