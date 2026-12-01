# WS1+WS2: rate-retrieval sweep across THINGS-EEG subjects

Subjects: 4 (sub-01, sub-02, sub-03, sub-04); seeds per subject: sub-01:1, sub-02:1, sub-03:1, sub-04:1.
Rate grid lambda_rate = ['0.5', '0.15', '0.05', '0.015', '0.005']; protocol: fidelity warm start, then branch into fidelity-continued vs NeuroZip (task loss through the frozen attention judge), same init and steps. bpp = modeled bits per stored single-trial sample; ratio = 16 / bpp vs fp16.

## Uncompressed ceiling (mean ± sd over subjects)

| evaluator | single img top5 | avg80 img top5 | avg80 img top1 |
|---|---|---|---|
| attn | 13.5 ± 5.8 | 29.1 ± 11.2 | 8.6 ± 4.4 |
| nice | 24.4 ± 8.3 | 55.0 ± 10.9 | 23.0 ± 6.0 |
| lin | 15.6 ± 6.2 | 49.9 ± 13.7 | 21.8 ± 9.9 |
| held-out classifier (top1, 200-way) | 6.8 ± 5.8 | 15.1 ± 13.9 (avg of 20 unseen reps) | |

Chance: top5 2.5%, top1 0.5%. attn = training judge; nice/lin/classifier are independent evaluators (different architecture and seed, never in a codec loss).

## Matched bitrate: NeuroZip minus fidelity (percentage points)

Fidelity interpolated in log-bpp at NeuroZip's bpp, per subject (seeds averaged). CI = 95% bootstrap over subjects; p = Wilcoxon signed-rank; wins = subjects with Δ>0.

| lambda | NZ bpp | ratio | metric | fidelity | NeuroZip | Δ (95% CI) | wins | p |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.049 | 325× | single attn img_top5 | 4.6 | 11.0 | +6.4 (+2.3, +10.5) | 4/4 | 0.12 |
| 0.5 | 0.049 | 325× | single nice img_top5 | 7.7 | 15.9 | +8.2 (+4.1, +12.3) | 4/4 | 0.12 |
| 0.5 | 0.049 | 325× | single lin img_top5 | 7.1 | 11.4 | +4.3 (+1.5, +7.4) | 4/4 | 0.12 |
| 0.5 | 0.049 | 325× | single attn txt_top5 | 4.0 | 7.2 | +3.2 (+1.3, +5.2) | 4/4 | 0.12 |
| 0.5 | 0.049 | 325× | avg80 attn img_top5 | 11.0 | 21.4 | +10.4 (+4.9, +15.9) | 4/4 | 0.12 |
| 0.5 | 0.049 | 325× | holdout-clf single_unseen | 2.1 | 3.4 | +1.3 (+0.2, +2.5) | 3/4 | 0.25 |
| 0.5 | 0.049 | 325× | avg80_ct nice img_top5 | 18.7 | 34.2 | +15.6 (+10.9, +19.2) | 4/4 | 0.12 |
| 0.5 | 0.049 | 325× | avg4_ct nice img_top5 | 13.2 | 25.2 | +12.0 (+7.7, +16.4) | 4/4 | 0.12 |
| 0.15 | 0.071 | 224× | single attn img_top5 | 4.8 | 11.2 | +6.4 (+3.1, +9.7) | 4/4 | 0.12 |
| 0.15 | 0.071 | 224× | single nice img_top5 | 7.7 | 15.4 | +7.7 (+3.6, +11.8) | 4/4 | 0.12 |
| 0.15 | 0.071 | 224× | single lin img_top5 | 7.2 | 12.0 | +4.8 (+1.9, +8.4) | 4/4 | 0.12 |
| 0.15 | 0.071 | 224× | single attn txt_top5 | 3.9 | 7.1 | +3.2 (+1.6, +5.0) | 4/4 | 0.12 |
| 0.15 | 0.071 | 224× | avg80 attn img_top5 | 10.3 | 22.1 | +11.8 (+5.6, +18.0) | 4/4 | 0.12 |
| 0.15 | 0.071 | 224× | holdout-clf single_unseen | 1.8 | 3.6 | +1.8 (+0.4, +3.4) | 4/4 | 0.12 |
| 0.15 | 0.071 | 224× | avg80_ct nice img_top5 | 18.0 | 34.0 | +16.0 (+12.1, +19.9) | 4/4 | 0.12 |
| 0.15 | 0.071 | 224× | avg4_ct nice img_top5 | 13.2 | 25.1 | +11.9 (+6.2, +17.7) | 4/4 | 0.12 |
| 0.05 | 0.086 | 187× | single attn img_top5 | 4.6 | 11.7 | +7.0 (+3.5, +10.7) | 4/4 | 0.12 |
| 0.05 | 0.086 | 187× | single nice img_top5 | 7.6 | 15.3 | +7.7 (+4.0, +11.3) | 4/4 | 0.12 |
| 0.05 | 0.086 | 187× | single lin img_top5 | 7.2 | 11.5 | +4.3 (+2.3, +6.7) | 4/4 | 0.12 |
| 0.05 | 0.086 | 187× | single attn txt_top5 | 3.8 | 7.2 | +3.4 (+1.3, +5.5) | 4/4 | 0.12 |
| 0.05 | 0.086 | 187× | avg80 attn img_top5 | 10.1 | 22.1 | +12.1 (+4.5, +19.7) | 4/4 | 0.12 |
| 0.05 | 0.086 | 187× | holdout-clf single_unseen | 2.0 | 3.8 | +1.8 (-0.2, +3.7) | 3/4 | 0.38 |
| 0.05 | 0.086 | 187× | avg80_ct nice img_top5 | 17.6 | 33.6 | +16.0 (+12.9, +19.1) | 4/4 | 0.12 |
| 0.05 | 0.086 | 187× | avg4_ct nice img_top5 | 13.0 | 25.6 | +12.6 (+7.9, +17.5) | 4/4 | 0.12 |
| 0.015 | 0.092 | 174× | single attn img_top5 | 4.7 | 11.2 | +6.5 (+2.5, +10.6) | 4/4 | 0.12 |
| 0.015 | 0.092 | 174× | single nice img_top5 | 7.5 | 15.2 | +7.7 (+3.7, +11.7) | 4/4 | 0.12 |
| 0.015 | 0.092 | 174× | single lin img_top5 | 7.3 | 11.9 | +4.6 (+1.9, +7.3) | 4/4 | 0.12 |
| 0.015 | 0.092 | 174× | single attn txt_top5 | 3.7 | 7.0 | +3.3 (+1.0, +5.5) | 4/4 | 0.12 |
| 0.015 | 0.092 | 174× | avg80 attn img_top5 | 10.9 | 22.5 | +11.6 (+3.4, +19.8) | 4/4 | 0.12 |
| 0.015 | 0.092 | 174× | holdout-clf single_unseen | 2.0 | 3.7 | +1.6 (+0.0, +3.2) | 3/4 | 0.25 |
| 0.015 | 0.092 | 174× | avg80_ct nice img_top5 | 17.3 | 34.6 | +17.3 (+14.5, +20.7) | 4/4 | 0.12 |
| 0.015 | 0.092 | 174× | avg4_ct nice img_top5 | 13.2 | 25.2 | +12.0 (+6.6, +17.5) | 4/4 | 0.12 |

## Bits saved at equal retrieval (BD-rate style)

Mean over the shared metric range of log2(bpp_fidelity / bpp_NeuroZip) at equal metric; saving = 1 − 2^−Δ. Positive = NeuroZip needs fewer bits for the same retrieval.

| metric | mean log2 ratio (95% CI) | rate saving | subjects + | p |
|---|---|---|---|---|
| holdout-clf avg_unseen | -0.19 (-0.41, 0.03) | -14% | 1/2 | 1 |

## NeuroZip vs classical DCT transform coding

DCT curve = Pareto envelope over the (kept coefficients x step) grid: best metric achievable at <= each rate. Matched: DCT envelope interpolated in log-bpp at NZ's bpp. Bits saved: log2(bpp_DCT / bpp_NZ) at equal metric over the shared range.

| metric | NZ bpp | DCT @ NZ bpp | NeuroZip | Δ (95% CI) | wins | p | DCT bits needed for NZ's score (× NZ bpp) |
|---|---|---|---|---|---|---|---|
| single attn img_top5 | 0.071 | 6.8 | 11.2 | +4.5 (+1.9, +7.3) | 4/4 | 0.12 | 3.0× (4/4 subj reach) |
| single attn img_top5 | 0.086 | 8.1 | 11.7 | +3.6 (+1.1, +6.7) | 4/4 | 0.12 | 3.1× (4/4 subj reach) |
| single nice img_top5 | 0.071 | 9.9 | 15.4 | +5.4 (+2.3, +9.1) | 4/4 | 0.12 | 1.8× (4/4 subj reach) |
| single nice img_top5 | 0.086 | 12.3 | 15.3 | +3.0 (+0.8, +5.7) | 4/4 | 0.12 | 1.5× (4/4 subj reach) |
| single lin img_top5 | 0.071 | 6.1 | 12.0 | +5.9 (+2.7, +10.5) | 4/4 | 0.12 | 3.8× (4/4 subj reach) |
| single lin img_top5 | 0.086 | 7.1 | 11.5 | +4.4 (+2.1, +7.8) | 4/4 | 0.12 | 2.6× (4/4 subj reach) |
| single attn txt_top5 | 0.071 | 4.5 | 7.1 | +2.6 (+1.3, +4.4) | 4/4 | 0.12 | 3.2× (4/4 subj reach) |
| single attn txt_top5 | 0.086 | 5.1 | 7.2 | +2.1 (+0.7, +3.7) | 4/4 | 0.12 | 3.7× (4/4 subj reach) |
| holdout-clf single_unseen | 0.071 | 2.1 | 3.6 | +1.5 (+0.1, +3.3) | 3/4 | 0.25 | 1.5× (3/4 subj reach) |
| holdout-clf single_unseen | 0.086 | 2.6 | 3.8 | +1.2 (-0.2, +3.0) | 3/4 | 0.38 | 1.8× (4/4 subj reach) |
| avg80_ct attn img_top5 | 0.071 | 18.9 | 23.2 | +4.3 (+1.6, +8.3) | 4/4 | 0.12 | 2.3× (4/4 subj reach) |
| avg80_ct attn img_top5 | 0.086 | 21.1 | 22.0 | +0.9 (-1.2, +3.1) | 2/4 | 0.29 | 1.4× (4/4 subj reach) |
| avg80_ct nice img_top5 | 0.071 | 35.1 | 34.0 | -1.1 (-4.5, +2.6) | 1/4 | 0.88 | 1.0× (4/4 subj reach) |
| avg80_ct nice img_top5 | 0.086 | 43.5 | 33.6 | -9.9 (-13.2, -4.4) | 0/4 | 0.12 | 0.8× (4/4 subj reach) |
| avg4_ct nice img_top5 | 0.071 | 21.4 | 25.1 | +3.7 (-0.1, +8.7) | 3/4 | 0.25 | 1.2× (4/4 subj reach) |
| avg4_ct nice img_top5 | 0.086 | 27.1 | 25.6 | -1.5 (-4.0, +2.2) | 1/4 | 0.62 | 1.0× (4/4 subj reach) |
| avg4_ct lin img_top5 | 0.071 | 12.9 | 19.7 | +6.8 (+3.1, +11.0) | 4/4 | 0.12 | 1.8× (4/4 subj reach) |
| avg4_ct lin img_top5 | 0.086 | 16.2 | 18.5 | +2.2 (-0.8, +5.1) | 3/4 | 0.25 | 1.4× (4/4 subj reach) |

## Does fidelity ever catch up? (max over the whole fidelity sweep vs NZ's cheapest point)

| metric | NZ @ lowest rate (bpp) | best fidelity at any rate (its bpp) | best DCT (its bpp) | subjects NZ-low ≥ fid-best |
|---|---|---|---|---|
| single attn img_top5 | 11.0 (0.049) | 5.1 (0.062) | 12.2 (0.525) | 4/4 |
| single nice img_top5 | 15.9 (0.049) | 8.0 (0.062) | 21.1 (0.484) | 4/4 |
| single lin img_top5 | 11.4 (0.049) | 7.5 (0.067) | 13.6 (0.482) | 4/4 |
| holdout-clf single_unseen | 3.4 (0.049) | 2.5 (0.070) | 6.5 (0.513) | 3/4 |

## Reconstruction cost (single-trial MSE on z-scored EEG, R² = 1 − MSE/var)

| lambda | fid bpp | NZ bpp | fid MSE | NZ MSE | NZ/fid MSE | fid R² | NZ R² |
|---|---|---|---|---|---|---|---|
| 0.5 | 0.035 | 0.049 | 0.369 | 0.452 | 1.224 | 0.628 | 0.545 |
| 0.15 | 0.061 | 0.071 | 0.363 | 0.451 | 1.241 | 0.634 | 0.546 |
| 0.05 | 0.081 | 0.086 | 0.369 | 0.454 | 1.231 | 0.628 | 0.543 |
| 0.015 | 0.090 | 0.092 | 0.366 | 0.459 | 1.254 | 0.631 | 0.538 |
| 0.005 | 0.095 | 0.095 | 0.372 | 0.467 | 1.256 | 0.625 | 0.529 |

## Where is the preserved signal? (10,000-permutation tests per subject)

Statistic: mean log(err_NZ / err_fid) on the set minus on the rest (negative = NeuroZip reconstructs the set relatively better). Spatial set = 13 occipito-parietal channels; temporal set = N170 window 150–200 ms. One-sided p vs random sets of equal size. Combined across subjects with Fisher's method.

| lambda | view | spatial stat (mean) | subjects p<0.05 | Fisher p | N170 stat | subjects p<0.05 | Fisher p |
|---|---|---|---|---|---|---|---|
| 0.5 | avg80 | +0.021 | 0/4 | 0.61 | +0.043 | 0/4 | 0.64 |
| 0.5 | single | -0.054 | 1/4 | 0.0032 | | | |
| 0.15 | avg80 | +0.009 | 0/4 | 0.26 | -0.004 | 0/4 | 0.41 |
| 0.15 | single | -0.068 | 2/4 | 0.00067 | | | |
| 0.05 | avg80 | -0.013 | 1/4 | 0.039 | +0.003 | 0/4 | 0.5 |
| 0.05 | single | -0.050 | 1/4 | 0.0058 | | | |
| 0.015 | avg80 | +0.001 | 0/4 | 0.6 | +0.036 | 0/4 | 0.93 |
| 0.015 | single | -0.062 | 1/4 | 0.0011 | | | |
| 0.005 | avg80 | +0.010 | 0/4 | 0.75 | -0.009 | 0/4 | 0.44 |
| 0.005 | single | -0.061 | 2/4 | 0.0043 | | | |
