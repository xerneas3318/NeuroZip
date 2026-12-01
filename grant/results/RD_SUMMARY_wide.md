# WS1+WS2: rate-retrieval sweep across THINGS-EEG subjects

Subjects: 2 (sub-01, sub-02); seeds per subject: sub-01:1, sub-02:1.
Rate grid lambda_rate = ['0.15', '0.015', '0.0015', '0.0003']; protocol: fidelity warm start, then branch into fidelity-continued vs NeuroZip (task loss through the frozen attention judge), same init and steps. bpp = modeled bits per stored single-trial sample; ratio = 16 / bpp vs fp16.

## Uncompressed ceiling (mean ± sd over subjects)

| evaluator | single img top5 | avg80 img top5 | avg80 img top1 |
|---|---|---|---|
| attn | 20.7 ± 0.0 | 50.5 ± 4.0 | 21.3 ± 4.2 |
| nice | 18.2 ± 0.6 | 47.2 ± 3.2 | 17.2 ± 0.2 |
| lin | 14.6 ± 0.5 | 53.2 ± 1.8 | 21.2 ± 0.3 |
| held-out classifier (top1, 200-way) | 14.8 ± 1.0 | 93.5 ± 1.5 (avg of 20 unseen reps) | |

Chance: top5 2.5%, top1 0.5%. attn = training judge; nice/lin/classifier are independent evaluators (different architecture and seed, never in a codec loss).

## Matched bitrate: NeuroZip minus fidelity (percentage points)

Fidelity interpolated in log-bpp at NeuroZip's bpp, per subject (seeds averaged). CI = 95% bootstrap over subjects; p = Wilcoxon signed-rank; wins = subjects with Δ>0.

| lambda | NZ bpp | ratio | metric | fidelity | NeuroZip | Δ (95% CI) | wins | p |
|---|---|---|---|---|---|---|---|---|
| 0.15 | 0.121 | 132× | single attn img_top5 | 9.1 | 20.0 | +10.9 (+10.0, +11.8) | 2/2 | 0.5 |
| 0.15 | 0.121 | 132× | single nice img_top5 | 10.5 | 16.3 | +5.8 (+5.0, +6.6) | 2/2 | 0.5 |
| 0.15 | 0.121 | 132× | single lin img_top5 | 9.6 | 15.6 | +6.0 (+5.2, +6.9) | 2/2 | 0.5 |
| 0.15 | 0.121 | 132× | single attn txt_top5 | 5.2 | 9.8 | +4.6 (+4.3, +4.8) | 2/2 | 0.5 |
| 0.15 | 0.121 | 132× | avg80 attn img_top5 | 20.3 | 31.5 | +11.2 (+10.7, +11.7) | 2/2 | 0.5 |
| 0.15 | 0.121 | 132× | holdout-clf single_unseen | 4.2 | 15.2 | +11.0 (+9.5, +12.4) | 2/2 | 0.5 |
| 0.015 | 0.446 | 36× | single attn img_top5 | 10.0 | 19.9 | +9.9 (+9.6, +10.1) | 2/2 | 0.5 |
| 0.015 | 0.446 | 36× | single nice img_top5 | 11.7 | 16.6 | +4.9 (+4.6, +5.2) | 2/2 | 0.5 |
| 0.015 | 0.446 | 36× | single lin img_top5 | 10.5 | 16.2 | +5.8 (+5.3, +6.2) | 2/2 | 0.5 |
| 0.015 | 0.446 | 36× | single attn txt_top5 | 5.5 | 10.0 | +4.4 (+4.1, +4.8) | 2/2 | 0.5 |
| 0.015 | 0.446 | 36× | avg80 attn img_top5 | 22.9 | 31.2 | +8.4 (+7.6, +9.2) | 2/2 | 0.5 |
| 0.015 | 0.446 | 36× | holdout-clf single_unseen | 5.0 | 15.3 | +10.3 (+9.3, +11.3) | 2/2 | 0.5 |
| 0.0015 | 0.788 | 20× | single attn img_top5 | 10.1 | 20.3 | +10.1 (+10.0, +10.3) | 2/2 | 0.5 |
| 0.0015 | 0.788 | 20× | single nice img_top5 | 11.5 | 16.4 | +4.9 (+4.5, +5.4) | 2/2 | 0.5 |
| 0.0015 | 0.788 | 20× | single lin img_top5 | 10.3 | 16.0 | +5.7 (+5.0, +6.3) | 2/2 | 0.5 |
| 0.0015 | 0.788 | 20× | single attn txt_top5 | 5.7 | 10.0 | +4.3 (+4.0, +4.6) | 2/2 | 0.5 |
| 0.0015 | 0.788 | 20× | avg80 attn img_top5 | 23.8 | 34.0 | +10.2 (+8.9, +11.5) | 2/2 | 0.5 |
| 0.0015 | 0.788 | 20× | holdout-clf single_unseen | 5.0 | 14.7 | +9.7 (+8.8, +10.6) | 2/2 | 0.5 |

## Bits saved at equal retrieval (BD-rate style)

Mean over the shared metric range of log2(bpp_fidelity / bpp_NeuroZip) at equal metric; saving = 1 − 2^−Δ. Positive = NeuroZip needs fewer bits for the same retrieval.

| metric | mean log2 ratio (95% CI) | rate saving | subjects + | p |
|---|---|---|---|---|

## NeuroZip vs classical DCT transform coding

DCT curve = Pareto envelope over the (kept coefficients x step) grid: best metric achievable at <= each rate. Matched: DCT envelope interpolated in log-bpp at NZ's bpp. Bits saved: log2(bpp_DCT / bpp_NZ) at equal metric over the shared range.

| metric | NZ bpp | DCT @ NZ bpp | NeuroZip | Δ (95% CI) | wins | p | DCT bits needed for NZ's score (× NZ bpp) |
|---|---|---|---|---|---|---|---|

## Does fidelity ever catch up? (max over the whole fidelity sweep vs NZ's cheapest point)

| metric | NZ @ lowest rate (bpp) | best fidelity at any rate (its bpp) | best DCT (its bpp) | subjects NZ-low ≥ fid-best |
|---|---|---|---|---|
| single attn img_top5 | 20.0 (0.121) | 10.7 (0.771) | nan (nan) | 2/2 |
| single nice img_top5 | 16.3 (0.121) | 12.1 (0.560) | nan (nan) | 2/2 |
| single lin img_top5 | 15.6 (0.121) | 11.0 (0.771) | nan (nan) | 2/2 |
| holdout-clf single_unseen | 15.2 (0.121) | 5.7 (0.771) | nan (nan) | 2/2 |

## Reconstruction cost (single-trial MSE on z-scored EEG, R² = 1 − MSE/var)

| lambda | fid bpp | NZ bpp | fid MSE | NZ MSE | NZ/fid MSE | fid R² | NZ R² |
|---|---|---|---|---|---|---|---|
| 0.15 | 0.087 | 0.121 | 0.739 | 0.784 | 1.060 | 0.327 | 0.287 |
| 0.015 | 0.365 | 0.446 | 0.689 | 0.755 | 1.095 | 0.373 | 0.314 |
| 0.0015 | 0.744 | 0.788 | 0.697 | 0.770 | 1.106 | 0.368 | 0.301 |
| 0.0003 | 0.801 | 0.842 | 0.717 | 0.788 | 1.100 | 0.348 | 0.284 |

## Where is the preserved signal? (10,000-permutation tests per subject)

Statistic: mean log(err_NZ / err_fid) on the set minus on the rest (negative = NeuroZip reconstructs the set relatively better). Spatial set = 13 occipito-parietal channels; temporal set = N170 window 150–200 ms. One-sided p vs random sets of equal size. Combined across subjects with Fisher's method.

| lambda | view | spatial stat (mean) | subjects p<0.05 | Fisher p | N170 stat | subjects p<0.05 | Fisher p |
|---|---|---|---|---|---|---|---|
| 0.15 | avg80 | -0.014 | 0/2 | 0.52 | -0.060 | 0/2 | 0.43 |
| 0.15 | single | -0.151 | 2/2 | 3.7e-07 | | | |
| 0.015 | avg80 | +0.022 | 0/2 | 0.66 | +0.033 | 0/2 | 0.85 |
| 0.015 | single | -0.178 | 2/2 | 7.2e-07 | | | |
| 0.0015 | avg80 | +0.028 | 0/2 | 0.53 | +0.008 | 0/2 | 0.63 |
| 0.0015 | single | -0.153 | 2/2 | 5.7e-06 | | | |
| 0.0003 | avg80 | -0.005 | 0/2 | 0.37 | -0.037 | 0/2 | 0.44 |
| 0.0003 | single | -0.153 | 2/2 | 1.9e-07 | | | |
