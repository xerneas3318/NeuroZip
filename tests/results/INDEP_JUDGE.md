# Independent, stimulus-disjoint judges (repeated-stimulus-confound control)

10 subjects, seed 0. Judges B and C are trained on the 16,540 train images only, never see a codec, and are scored zero-shot on the 200 unseen test images, so they are neither circular nor stimulus-confounded (arXiv 2508.00531). Fidelity is interpolated at NeuroZip's bpp per subject. p: exact paired sign-flip test.

## Image top1 (chance 0.5%)

| judge | view | raw ceiling | tier | NZ bpp | fidelity @ NZ bpp | NeuroZip | Δ | 95% CI of Δ | NZ/fid | NZ wins | p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A: attn (codec's own judge — circular) | avg80 | 13.1 ± 4.3 | low | 0.139 | 6.0 ± 2.7 | 6.9 ± 3.1 | 0.9 ± 1.6 | [-0.0, +1.8] | 1.15× | 7/10 | 0.102 |
| A: attn (codec's own judge — circular) | avg80 | 13.1 ± 4.3 | med | 0.221 | 6.0 ± 2.9 | 6.3 ± 2.9 | 0.3 ± 1.3 | [-0.4, +1.1] | 1.05× | 4/10 | 0.555 |
| A: attn (codec's own judge — circular) | avg80 | 13.1 ± 4.3 | high | 0.251 | 6.2 ± 2.8 | 7.0 ± 3.6 | 0.9 ± 1.8 | [-0.1, +2.0] | 1.15× | 5/10 | 0.168 |
| A: attn (codec's own judge — circular) | single | 6.0 ± 1.8 | low | 0.139 | 3.1 ± 1.2 | 5.4 ± 1.5 | 2.4 ± 0.6 | [+2.0, +2.8] | 1.78× | 10/10 | 0.00195 |
| A: attn (codec's own judge — circular) | single | 6.0 ± 1.8 | med | 0.221 | 3.0 ± 1.1 | 5.4 ± 1.5 | 2.5 ± 0.8 | [+2.0, +2.9] | 1.84× | 10/10 | 0.00195 |
| A: attn (codec's own judge — circular) | single | 6.0 ± 1.8 | high | 0.251 | 2.9 ± 1.1 | 5.4 ± 1.5 | 2.5 ± 0.7 | [+2.1, +2.9] | 1.85× | 10/10 | 0.00195 |
| B: conv, different arch+seed (independent) | avg80 | 7.0 ± 3.2 | low | 0.139 | 2.8 ± 1.3 | 3.0 ± 1.1 | 0.2 ± 1.6 | [-0.7, +1.1] | 1.08× | 6/10 | 0.674 |
| B: conv, different arch+seed (independent) | avg80 | 7.0 ± 3.2 | med | 0.221 | 2.6 ± 1.2 | 2.8 ± 1.3 | 0.2 ± 0.9 | [-0.3, +0.7] | 1.07× | 5/10 | 0.605 |
| B: conv, different arch+seed (independent) | avg80 | 7.0 ± 3.2 | high | 0.251 | 2.3 ± 1.4 | 3.0 ± 1.0 | 0.8 ± 1.5 | [-0.1, +1.6] | 1.33× | 6/10 | 0.172 |
| B: conv, different arch+seed (independent) | single | 5.7 ± 1.5 | low | 0.139 | 2.6 ± 1.0 | 3.9 ± 1.1 | 1.3 ± 0.4 | [+1.1, +1.5] | 1.49× | 10/10 | 0.00195 |
| B: conv, different arch+seed (independent) | single | 5.7 ± 1.5 | med | 0.221 | 2.6 ± 0.9 | 3.9 ± 1.1 | 1.3 ± 0.4 | [+1.1, +1.6] | 1.51× | 10/10 | 0.00195 |
| B: conv, different arch+seed (independent) | single | 5.7 ± 1.5 | high | 0.251 | 2.6 ± 1.0 | 3.9 ± 1.0 | 1.3 ± 0.5 | [+1.0, +1.6] | 1.51× | 10/10 | 0.00195 |
| C: ridge, linear (independent) | avg80 | 16.1 ± 4.4 | low | 0.139 | 5.3 ± 2.3 | 5.9 ± 1.4 | 0.6 ± 1.7 | [-0.3, +1.6] | 1.11× | 5/10 | 0.326 |
| C: ridge, linear (independent) | avg80 | 16.1 ± 4.4 | med | 0.221 | 5.4 ± 2.4 | 5.6 ± 2.2 | 0.2 ± 1.4 | [-0.6, +1.0] | 1.04× | 7/10 | 0.645 |
| C: ridge, linear (independent) | avg80 | 16.1 ± 4.4 | high | 0.251 | 5.4 ± 2.5 | 5.3 ± 1.5 | -0.1 ± 2.0 | [-1.3, +1.1] | 0.98× | 3/10 | 0.906 |
| C: ridge, linear (independent) | single | 4.7 ± 1.1 | low | 0.139 | 2.8 ± 0.8 | 3.9 ± 0.8 | 1.1 ± 0.3 | [+0.9, +1.3] | 1.39× | 10/10 | 0.00195 |
| C: ridge, linear (independent) | single | 4.7 ± 1.1 | med | 0.221 | 2.7 ± 0.8 | 3.9 ± 0.8 | 1.1 ± 0.3 | [+0.9, +1.3] | 1.40× | 10/10 | 0.00195 |
| C: ridge, linear (independent) | single | 4.7 ± 1.1 | high | 0.251 | 2.7 ± 0.8 | 3.9 ± 0.8 | 1.2 ± 0.2 | [+1.0, +1.3] | 1.44× | 10/10 | 0.00195 |

## Image top5 (chance 2.5%)

| judge | view | raw ceiling | tier | NZ bpp | fidelity @ NZ bpp | NeuroZip | Δ | 95% CI of Δ | NZ/fid | NZ wins | p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A: attn (codec's own judge — circular) | avg80 | 39.5 ± 7.8 | low | 0.139 | 20.0 ± 8.3 | 25.2 ± 8.0 | 5.2 ± 3.7 | [+3.0, +7.3] | 1.26× | 9/10 | 0.00586 |
| A: attn (codec's own judge — circular) | avg80 | 39.5 ± 7.8 | med | 0.221 | 20.2 ± 7.6 | 23.6 ± 7.7 | 3.4 ± 3.2 | [+1.5, +5.3] | 1.17× | 8/10 | 0.00977 |
| A: attn (codec's own judge — circular) | avg80 | 39.5 ± 7.8 | high | 0.251 | 21.4 ± 7.9 | 24.6 ± 8.0 | 3.2 ± 3.7 | [+1.0, +5.3] | 1.15× | 8/10 | 0.0273 |
| A: attn (codec's own judge — circular) | single | 20.6 ± 5.0 | low | 0.139 | 11.6 ± 4.0 | 18.8 ± 4.4 | 7.2 ± 1.8 | [+6.2, +8.2] | 1.62× | 10/10 | 0.00195 |
| A: attn (codec's own judge — circular) | single | 20.6 ± 5.0 | med | 0.221 | 11.4 ± 3.5 | 18.6 ± 4.4 | 7.2 ± 2.0 | [+6.1, +8.4] | 1.63× | 10/10 | 0.00195 |
| A: attn (codec's own judge — circular) | single | 20.6 ± 5.0 | high | 0.251 | 11.4 ± 3.4 | 18.8 ± 4.3 | 7.4 ± 1.8 | [+6.4, +8.5] | 1.65× | 10/10 | 0.00195 |
| B: conv, different arch+seed (independent) | avg80 | 22.6 ± 9.2 | low | 0.139 | 10.9 ± 4.6 | 13.1 ± 3.4 | 2.1 ± 2.6 | [+0.6, +3.6] | 1.20× | 8/10 | 0.0293 |
| B: conv, different arch+seed (independent) | avg80 | 22.6 ± 9.2 | med | 0.221 | 10.6 ± 4.0 | 12.7 ± 2.8 | 2.1 ± 2.0 | [+0.8, +3.2] | 1.20× | 9/10 | 0.0137 |
| B: conv, different arch+seed (independent) | avg80 | 22.6 ± 9.2 | high | 0.251 | 10.6 ± 4.7 | 12.8 ± 4.1 | 2.2 ± 2.2 | [+0.8, +3.5] | 1.21× | 7/10 | 0.0234 |
| B: conv, different arch+seed (independent) | single | 19.4 ± 4.3 | low | 0.139 | 10.2 ± 3.2 | 14.4 ± 3.3 | 4.1 ± 1.2 | [+3.4, +4.8] | 1.40× | 10/10 | 0.00195 |
| B: conv, different arch+seed (independent) | single | 19.4 ± 4.3 | med | 0.221 | 10.1 ± 3.0 | 14.1 ± 3.5 | 4.1 ± 1.4 | [+3.2, +4.9] | 1.40× | 10/10 | 0.00195 |
| B: conv, different arch+seed (independent) | single | 19.4 ± 4.3 | high | 0.251 | 10.2 ± 3.1 | 14.2 ± 3.3 | 4.1 ± 1.3 | [+3.3, +4.8] | 1.40× | 10/10 | 0.00195 |
| C: ridge, linear (independent) | avg80 | 42.5 ± 6.6 | low | 0.139 | 18.4 ± 6.6 | 20.8 ± 5.9 | 2.4 ± 4.5 | [-0.2, +4.9] | 1.13× | 7/10 | 0.125 |
| C: ridge, linear (independent) | avg80 | 42.5 ± 6.6 | med | 0.221 | 18.0 ± 6.2 | 19.6 ± 5.9 | 1.6 ± 3.3 | [-0.3, +3.5] | 1.09× | 6/10 | 0.16 |
| C: ridge, linear (independent) | avg80 | 42.5 ± 6.6 | high | 0.251 | 18.4 ± 6.3 | 20.2 ± 4.6 | 1.8 ± 3.3 | [-0.1, +3.8] | 1.10× | 7/10 | 0.131 |
| C: ridge, linear (independent) | single | 16.2 ± 2.9 | low | 0.139 | 10.7 ± 2.6 | 14.0 ± 2.4 | 3.3 ± 0.9 | [+2.8, +3.8] | 1.31× | 10/10 | 0.00195 |
| C: ridge, linear (independent) | single | 16.2 ± 2.9 | med | 0.221 | 10.7 ± 2.4 | 13.9 ± 2.5 | 3.2 ± 0.7 | [+2.8, +3.7] | 1.30× | 10/10 | 0.00195 |
| C: ridge, linear (independent) | single | 16.2 ± 2.9 | high | 0.251 | 10.6 ± 2.4 | 14.0 ± 2.4 | 3.4 ± 0.7 | [+3.0, +3.8] | 1.32× | 10/10 | 0.00195 |

## Across seeds: single-trial image top-5 (3 seeds, 10 subjects)

Per subject, Δ (NeuroZip − fidelity @ NZ bpp) averaged over seeds, then paired across subjects.

| judge | tier | Δ per seed (mean over subjects) | Δ seed-averaged | 95% CI | NZ wins | p |
|---|---|---|---|---|---|---|
| A: attn (codec's own judge — circular) | low | +7.2, +8.4, +6.9 | +7.5 | [+6.6, +8.3] | 10/10 | 0.00195 |
| A: attn (codec's own judge — circular) | med | +7.2, +8.7, +7.0 | +7.6 | [+6.8, +8.5] | 10/10 | 0.00195 |
| A: attn (codec's own judge — circular) | high | +7.4, +8.5, +7.1 | +7.6 | [+6.9, +8.4] | 10/10 | 0.00195 |
| B: conv, different arch+seed (independent) | low | +4.1, +4.8, +4.7 | +4.5 | [+3.9, +5.1] | 10/10 | 0.00195 |
| B: conv, different arch+seed (independent) | med | +4.1, +4.8, +4.7 | +4.5 | [+3.8, +5.3] | 10/10 | 0.00195 |
| B: conv, different arch+seed (independent) | high | +4.1, +4.6, +4.7 | +4.5 | [+3.8, +5.1] | 10/10 | 0.00195 |
| C: ridge, linear (independent) | low | +3.3, +3.7, +3.2 | +3.4 | [+3.0, +3.8] | 10/10 | 0.00195 |
| C: ridge, linear (independent) | med | +3.2, +3.9, +3.3 | +3.5 | [+3.1, +3.9] | 10/10 | 0.00195 |
| C: ridge, linear (independent) | high | +3.4, +3.7, +3.4 | +3.5 | [+3.0, +4.0] | 10/10 | 0.00195 |
