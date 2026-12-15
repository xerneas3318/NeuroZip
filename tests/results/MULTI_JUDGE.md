# Multi-judge training

10 subjects, seed 0. Both NeuroZip arms start from the same fidelity checkpoint and train the same number of steps; single = task loss through judge A, multi = mean task loss through A, A2 and B2. B and C never take part in training. Gain = NeuroZip minus fidelity at the arm's own bitrate (fidelity interpolated in log-bpp). Image top-5, 200-way (chance 2.5%), in percentage points.

## single

| judge | tier | single-judge gain [95% CI] | multi-judge gain [95% CI] | multi − single [95% CI] | multi better | p |
|---|---|---|---|---|---|---|
| A: attn (trained through by both NZ arms) | low | +6.8 [+5.6, +7.9] | +6.9 [+5.9, +7.9] | +0.2 [-0.0, +0.4] | 6/10 | 0.221 |
| A: attn (trained through by both NZ arms) | med | +7.1 [+5.9, +8.3] | +7.2 [+6.2, +8.3] | +0.2 [-0.1, +0.4] | 5/10 | 0.295 |
| A: attn (trained through by both NZ arms) | high | +7.2 [+5.9, +8.3] | +7.3 [+6.3, +8.4] | +0.2 [+0.0, +0.4] | 8/10 | 0.121 |
| A2: attn, 2nd seed (multi arm only) | low | +7.0 [+5.9, +8.0] | +7.9 [+6.8, +8.8] | +0.9 [+0.5, +1.4] | 10/10 | 0.00195 |
| A2: attn, 2nd seed (multi arm only) | med | +7.3 [+6.2, +8.3] | +8.3 [+7.2, +9.2] | +1.0 [+0.5, +1.6] | 10/10 | 0.00195 |
| A2: attn, 2nd seed (multi arm only) | high | +7.2 [+6.3, +8.1] | +8.2 [+7.1, +9.2] | +1.0 [+0.6, +1.5] | 10/10 | 0.00195 |
| B2: conv (multi arm only) | low | +3.3 [+2.6, +4.0] | +6.0 [+5.3, +6.6] | +2.6 [+1.9, +3.6] | 10/10 | 0.00195 |
| B2: conv (multi arm only) | med | +3.4 [+2.8, +4.0] | +6.2 [+5.7, +6.8] | +2.9 [+2.2, +3.5] | 10/10 | 0.00195 |
| B2: conv (multi arm only) | high | +3.5 [+2.9, +4.1] | +6.4 [+5.7, +7.0] | +2.9 [+2.2, +3.6] | 10/10 | 0.00195 |
| B: conv, held out (never trained through) | low | +3.8 [+3.1, +4.5] | +5.6 [+4.9, +6.4] | +1.8 [+1.1, +2.7] | 10/10 | 0.00195 |
| B: conv, held out (never trained through) | med | +3.9 [+3.4, +4.4] | +6.0 [+5.4, +6.7] | +2.1 [+1.7, +2.6] | 10/10 | 0.00195 |
| B: conv, held out (never trained through) | high | +3.9 [+3.3, +4.5] | +6.1 [+5.5, +6.7] | +2.2 [+1.6, +2.8] | 10/10 | 0.00195 |
| C: ridge, held out (never trained through) | low | +3.2 [+2.7, +3.8] | +3.6 [+3.1, +4.1] | +0.4 [+0.1, +0.7] | 6/10 | 0.0605 |
| C: ridge, held out (never trained through) | med | +3.4 [+2.8, +4.1] | +3.7 [+3.2, +4.3] | +0.3 [+0.1, +0.6] | 7/10 | 0.0391 |
| C: ridge, held out (never trained through) | high | +3.3 [+2.7, +3.9] | +3.7 [+3.1, +4.3] | +0.4 [+0.0, +0.9] | 7/10 | 0.0859 |

## avg80

| judge | tier | single-judge gain [95% CI] | multi-judge gain [95% CI] | multi − single [95% CI] | multi better | p |
|---|---|---|---|---|---|---|
| A: attn (trained through by both NZ arms) | low | +1.4 [-0.5, +3.0] | +0.4 [-1.8, +2.4] | -1.0 [-1.7, -0.1] | 3/10 | 0.0547 |
| A: attn (trained through by both NZ arms) | med | +1.3 [-0.8, +3.5] | +0.3 [-1.8, +2.2] | -1.0 [-2.5, +0.5] | 3/10 | 0.25 |
| A: attn (trained through by both NZ arms) | high | +0.2 [-2.0, +2.7] | +1.0 [-0.8, +2.8] | +0.9 [-0.5, +2.1] | 6/10 | 0.281 |
| A2: attn, 2nd seed (multi arm only) | low | +1.8 [+0.4, +3.2] | +1.6 [-0.3, +3.4] | -0.2 [-1.0, +0.7] | 4/10 | 0.736 |
| A2: attn, 2nd seed (multi arm only) | med | +2.6 [+1.1, +4.4] | +1.5 [-0.1, +3.3] | -1.0 [-1.9, -0.2] | 2/10 | 0.043 |
| A2: attn, 2nd seed (multi arm only) | high | +1.4 [-0.4, +3.0] | +1.8 [-0.2, +3.7] | +0.4 [-1.0, +1.7] | 5/10 | 0.641 |
| B2: conv (multi arm only) | low | +1.0 [-0.0, +2.1] | +5.5 [+3.1, +8.4] | +4.5 [+1.8, +7.8] | 9/10 | 0.00586 |
| B2: conv (multi arm only) | med | +0.4 [-0.8, +1.7] | +5.1 [+2.8, +7.4] | +4.7 [+2.4, +7.3] | 9/10 | 0.00391 |
| B2: conv (multi arm only) | high | +0.1 [-1.8, +1.9] | +5.9 [+3.9, +8.0] | +5.9 [+3.3, +8.4] | 9/10 | 0.00391 |
| B: conv, held out (never trained through) | low | +0.9 [-0.9, +2.5] | +3.8 [+1.9, +6.0] | +2.9 [+1.0, +5.0] | 8/10 | 0.0215 |
| B: conv, held out (never trained through) | med | +0.8 [-0.8, +2.6] | +3.8 [+1.8, +5.6] | +2.9 [+1.4, +4.8] | 10/10 | 0.00195 |
| B: conv, held out (never trained through) | high | +0.7 [-1.0, +2.5] | +4.0 [+2.2, +5.9] | +3.4 [+2.0, +4.8] | 10/10 | 0.00195 |
| C: ridge, held out (never trained through) | low | +1.6 [-0.4, +3.1] | +1.3 [-0.6, +3.0] | -0.3 [-1.4, +0.8] | 5/10 | 0.668 |
| C: ridge, held out (never trained through) | med | +0.2 [-1.7, +2.2] | +0.4 [-1.8, +2.6] | +0.2 [-0.7, +1.1] | 4/10 | 0.732 |
| C: ridge, held out (never trained through) | high | -1.4 [-3.1, +0.1] | -1.1 [-3.1, +0.9] | +0.4 [-0.7, +1.4] | 5/10 | 0.598 |

## Bitrates (mean over subjects, bits per sample)

| tier | fidelity | NeuroZip single | NeuroZip multi |
|---|---|---|---|
| low | 0.115 | 0.134 | 0.137 |
| med | 0.209 | 0.223 | 0.224 |
| high | 0.240 | 0.250 | 0.251 |
