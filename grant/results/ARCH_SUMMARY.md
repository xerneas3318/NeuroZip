# WS3: architecture extensions (single-trial view)

Each extension vs its own fidelity control, shared warm start, same steps. Raw (uncompressed) reference:

| variant | bpp | MSE | img@5 attn | img@5 NICE | img@5 lin | txt@5 | clf@1 | n |
|---|---|---|---|---|---|---|---|---|
| raw (no compression) | 16.000 | 0.000 | 22.6 | 21.0 | 16.8 | 11.3 | 21.7 | 3 |

## Multi-judge task terms

img = CLIP-image judge (default NeuroZip); txt = CLIP-text judge; cls = 1,654-way train-concept classifier; multi = img+txt+cls; feat = label-free feature matching (judge embedding of the original epoch as target, needs no stimulus labels).

**lambda_rate = 0.05**

| variant | bpp | MSE | img@5 attn | img@5 NICE | img@5 lin | txt@5 | clf@1 | n |
|---|---|---|---|---|---|---|---|---|
| fid | 0.158 | 0.607 | 12.5 | 13.9 | 13.0 | 7.3 | 9.9 | 3 |
| img | 0.174 | 0.659 | 22.0 | 18.9 | 18.4 | 11.5 | 20.5 | 3 |
| txt | 0.164 | 0.652 | 19.8 | 18.4 | 17.0 | 11.4 | 18.3 | 3 |
| cls | 0.158 | 0.607 | 12.6 | 13.9 | 13.0 | 7.3 | 10.0 | 3 |
| multi | 0.177 | 0.666 | 22.1 | 19.1 | 18.7 | 11.9 | 21.3 | 3 |
| feat | 0.198 | 0.687 | 23.3 | 19.5 | 19.8 | 11.8 | 23.6 | 3 |

**lambda_rate = 0.005**

| variant | bpp | MSE | img@5 attn | img@5 NICE | img@5 lin | txt@5 | clf@1 | n |
|---|---|---|---|---|---|---|---|---|
| fid | 0.227 | 0.614 | 12.0 | 13.8 | 12.3 | 7.2 | 9.6 | 3 |
| img | 0.236 | 0.680 | 22.2 | 18.8 | 18.3 | 11.6 | 20.2 | 3 |
| txt | 0.231 | 0.667 | 19.6 | 17.9 | 16.8 | 11.6 | 17.5 | 3 |
| cls | 0.227 | 0.614 | 11.9 | 13.8 | 12.3 | 7.2 | 9.6 | 3 |
| multi | 0.235 | 0.691 | 22.0 | 19.0 | 18.5 | 11.8 | 20.7 | 3 |
| feat | 0.247 | 0.717 | 23.1 | 19.5 | 19.7 | 11.8 | 23.6 | 3 |

**lambda_rate = 0.0005**

| variant | bpp | MSE | img@5 attn | img@5 NICE | img@5 lin | txt@5 | clf@1 | n |
|---|---|---|---|---|---|---|---|---|
| fid | 0.242 | 0.631 | 11.7 | 13.5 | 12.3 | 7.3 | 8.6 | 3 |
| img | 0.246 | 0.678 | 22.3 | 18.6 | 18.2 | 11.5 | 19.8 | 3 |
| txt | 0.242 | 0.668 | 19.6 | 18.0 | 16.8 | 11.4 | 17.4 | 3 |
| cls | 0.242 | 0.631 | 11.8 | 13.6 | 12.3 | 7.3 | 8.8 | 3 |
| multi | 0.245 | 0.689 | 22.2 | 18.9 | 18.4 | 11.8 | 20.2 | 3 |
| feat | 0.257 | 0.713 | 23.2 | 19.3 | 19.3 | 11.9 | 23.5 | 3 |

## Streaming / causal codec (28 ms algorithmic lookahead)

**lambda_rate = 0.05**

| variant | bpp | MSE | img@5 attn | img@5 NICE | img@5 lin | txt@5 | clf@1 | n |
|---|---|---|---|---|---|---|---|---|
| fid | 0.129 | 0.689 | 6.7 | 9.7 | 9.1 | 4.6 | 3.9 | 3 |
| nz | 0.149 | 0.740 | 20.8 | 17.5 | 16.7 | 10.9 | 17.3 | 3 |

**lambda_rate = 0.005**

| variant | bpp | MSE | img@5 attn | img@5 NICE | img@5 lin | txt@5 | clf@1 | n |
|---|---|---|---|---|---|---|---|---|
| fid | 0.215 | 0.717 | 6.2 | 8.8 | 8.3 | 4.3 | 3.2 | 3 |
| nz | 0.231 | 0.771 | 20.6 | 17.4 | 16.2 | 10.9 | 17.3 | 3 |

**lambda_rate = 0.0005**

| variant | bpp | MSE | img@5 attn | img@5 NICE | img@5 lin | txt@5 | clf@1 | n |
|---|---|---|---|---|---|---|---|---|
| fid | 0.242 | 0.727 | 6.6 | 9.5 | 9.0 | 4.7 | 3.6 | 3 |
| nz | 0.249 | 0.779 | 20.3 | 17.2 | 16.1 | 10.7 | 15.7 | 3 |

## Progressive: one nested-prefix bitstream, decoded at 4 prefix lengths

Rows: objective / latent channels decoded (k of 32).

| variant | bpp | MSE | img@5 attn | img@5 NICE | img@5 lin | txt@5 | clf@1 | n |
|---|---|---|---|---|---|---|---|---|
| fid k=4 | 0.038 | 0.757 | 7.6 | 9.4 | 8.7 | 5.0 | 3.8 | 3 |
| fid k=8 | 0.070 | 0.694 | 9.1 | 11.2 | 10.2 | 5.8 | 5.8 | 3 |
| fid k=16 | 0.110 | 0.681 | 9.6 | 11.8 | 10.7 | 6.1 | 6.6 | 3 |
| fid k=32 | 0.143 | 0.680 | 9.7 | 11.9 | 10.8 | 6.2 | 6.7 | 3 |
| nz k=4 | 0.043 | 0.792 | 19.4 | 16.2 | 15.1 | 10.3 | 13.7 | 3 |
| nz k=8 | 0.075 | 0.738 | 21.1 | 17.8 | 16.9 | 11.1 | 18.1 | 3 |
| nz k=16 | 0.112 | 0.733 | 21.2 | 17.8 | 17.0 | 11.2 | 18.2 | 3 |
| nz k=32 | 0.145 | 0.733 | 21.1 | 17.8 | 17.0 | 11.2 | 18.3 | 3 |

## Discrete bottleneck: residual VQ (RQ-VAE style), depth-progressive

8 codebooks x 256 entries, quantizer-dropout training; fixed-length rate (bpp = depth x 32 x 8 bits / 15,750 samples).

| variant | bpp | MSE | img@5 attn | img@5 NICE | img@5 lin | txt@5 | clf@1 | n |
|---|---|---|---|---|---|---|---|---|
| fid depth=1 | 0.016 | 0.765 | 6.7 | 8.6 | 8.0 | 4.6 | 3.3 | 3 |
| fid depth=2 | 0.033 | 0.734 | 8.1 | 9.9 | 9.4 | 5.2 | 4.7 | 3 |
| fid depth=4 | 0.065 | 0.723 | 8.3 | 10.6 | 9.8 | 5.3 | 5.2 | 3 |
| fid depth=8 | 0.130 | 0.721 | 8.5 | 10.6 | 10.0 | 5.3 | 5.2 | 3 |
| nz depth=1 | 0.016 | 0.802 | 16.9 | 15.0 | 14.2 | 9.6 | 11.0 | 3 |
| nz depth=2 | 0.033 | 0.781 | 20.2 | 17.0 | 16.1 | 10.6 | 16.0 | 3 |
| nz depth=4 | 0.065 | 0.776 | 21.0 | 17.6 | 16.7 | 11.1 | 17.3 | 3 |
| nz depth=8 | 0.130 | 0.775 | 21.1 | 17.7 | 16.8 | 11.1 | 17.4 | 3 |

## Capacity scaling (codec width, lambda_rate = 0.005)

| hidden | params | variant | bpp | MSE | img@5 attn | img@5 NICE | img@5 lin | txt@5 | clf@1 | n |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 34,703 | fid | 0.174 | 0.782 | 10.0 | 12.2 | 11.3 | 6.2 | 6.7 | 3 |
| 16 | 34,703 | nz | 0.185 | 0.810 | 21.0 | 17.7 | 16.5 | 11.1 | 17.8 | 3 |
| 32 | 101,023 | fid | 0.186 | 0.714 | 11.2 | 13.0 | 11.9 | 6.8 | 8.7 | 3 |
| 32 | 101,023 | nz | 0.197 | 0.751 | 21.9 | 18.3 | 17.4 | 11.4 | 19.8 | 3 |
| 64 | 328,895 | fid | 0.213 | 0.632 | 12.5 | 14.0 | 12.6 | 7.3 | 9.6 | 3 |
| 64 | 328,895 | nz | 0.219 | 0.670 | 22.2 | 18.8 | 18.3 | 11.5 | 20.6 | 3 |
| 128 | 1,165,567 | fid | 0.227 | 0.614 | 12.0 | 13.8 | 12.3 | 7.2 | 9.6 | 3 |
| 128 | 1,165,567 | nz | 0.236 | 0.680 | 22.2 | 18.8 | 18.3 | 11.6 | 20.2 | 3 |
| 256 | 4,362,623 | fid | 0.245 | 0.629 | 11.7 | 13.2 | 12.3 | 6.9 | 8.6 | 3 |
| 256 | 4,362,623 | nz | 0.257 | 0.686 | 22.4 | 18.9 | 18.4 | 11.4 | 20.0 | 3 |

## Training-set size (equal optimizer steps, lambda_rate = 0.005)

| variant | bpp | MSE | img@5 attn | img@5 NICE | img@5 lin | txt@5 | clf@1 | n |
|---|---|---|---|---|---|---|---|---|
| fid n=4000 | 0.215 | 0.697 | 10.1 | 11.9 | 11.0 | 6.1 | 6.9 | 3 |
| nz n=4000 | 0.244 | 0.784 | 10.9 | 11.1 | 10.3 | 6.7 | 5.4 | 3 |
| fid n=16000 | 0.221 | 0.645 | 11.4 | 13.0 | 11.9 | 6.6 | 8.4 | 3 |
| nz n=16000 | 0.235 | 0.709 | 18.6 | 16.7 | 15.5 | 10.4 | 14.9 | 3 |
| fid n=66160 | 0.229 | 0.623 | 12.0 | 13.8 | 12.3 | 7.0 | 9.3 | 3 |
| nz n=66160 | 0.236 | 0.681 | 22.0 | 18.8 | 18.4 | 11.6 | 20.2 | 3 |

# WS1: cross-subject (leave-one-subject-out) with a subject-adapter judge

pool0 = pooled judge with the mean subject layer (zero-shot); poolcal = subject layer fitted on the held-out subject's labeled train split (body frozen); own = within-subject judge. Codecs: pool_* trained on the other 9 subjects only; own_* trained on the held-out subject (ceiling).

| held-out | raw img@5 pool0 | poolcal | own | NICE |
|---|---|---|---|---|
| sub-02 | 7.6 | 14.0 | 20.7 | 18.8 |
| sub-05 | 4.6 | 10.8 | 17.4 | 17.1 |
| sub-08 | 10.0 | 15.5 | 26.7 | 28.3 |
| sub-10 | 11.1 | 14.5 | 29.7 | 26.8 |

| lambda | codec | bpp | MSE | img@5 own judge | img@5 NICE | img@5 poolcal | clf@1 | n |
|---|---|---|---|---|---|---|---|---|
| 0.05 | pool_fid | 0.153 | 0.725 | 12.8 | 15.2 | 9.6 | 12.4 | 4 |
| 0.05 | pool_nz | 0.158 | 0.760 | 15.6 | 16.4 | 11.4 | 16.0 | 4 |
| 0.05 | own_fid | 0.145 | 0.649 | 13.8 | 15.4 | 9.5 | 13.8 | 4 |
| 0.05 | own_nz | 0.168 | 0.705 | 24.1 | 20.7 | 13.4 | 25.4 | 4 |
| 0.005 | pool_fid | 0.219 | 0.726 | 12.6 | 14.7 | 9.4 | 11.4 | 4 |
| 0.005 | pool_nz | 0.222 | 0.767 | 15.6 | 16.5 | 11.5 | 16.2 | 4 |
| 0.005 | own_fid | 0.226 | 0.644 | 13.6 | 14.9 | 9.7 | 13.7 | 4 |
| 0.005 | own_nz | 0.233 | 0.699 | 24.0 | 20.8 | 13.6 | 24.7 | 4 |

# Edge / CPU characterization (Macbook-Pro, arm, 1 thread)

| model | params | enc MMACs/epoch | int8 size (KB) | encode ms/epoch (torch) | ORT fp32 | ORT int8 | real-time factor | int8 code agreement |
|---|---|---|---|---|---|---|---|---|
| h16 | 34,703 | 4.3 | 45 | 0.13 | 0.16 | 0.08 | 7502x | 0.955 |
| h32 | 101,023 | 9.5 | 82 | 0.18 | 0.25 | 0.12 | 5557x | 0.949 |
| h64 | 328,895 | 22.4 | 197 | 0.26 | 0.44 | 0.22 | 3852x | 0.941 |
| h128 | 1,165,567 | 58.5 | 589 | 0.39 | 0.93 | 0.48 | 2548x | 0.935 |
| h256 | 4,362,623 | 171.5 | 2020 | 0.75 | 1.57 | 1.15 | 1325x | 0.924 |
| h128_causal | 1,050,879 | 58.5 | 594 | 0.41 | 1.13 | 0.68 | 2431x | 0.937 |

# Edge / CPU characterization (arch, x86_64, 1 thread)

| model | params | enc MMACs/epoch | int8 size (KB) | encode ms/epoch (torch) | ORT fp32 | ORT int8 | real-time factor | int8 code agreement |
|---|---|---|---|---|---|---|---|---|
| h16 | 34,703 | 4.3 | 45 | 0.20 | 0.12 | 0.35 | 4929x | 0.955 |
| h32 | 101,023 | 9.5 | 82 | 0.29 | 0.21 | 0.57 | 3507x | 0.949 |
| h64 | 328,895 | 22.4 | 197 | 0.52 | 0.70 | 1.24 | 1913x | 0.941 |
| h128 | 1,165,567 | 58.5 | 589 | 1.31 | 1.59 | 2.98 | 764x | 0.935 |
| h256 | 4,362,623 | 171.5 | 2020 | 4.91 | 2.60 | 7.27 | 204x | 0.924 |
| h128_causal | 1,050,879 | 58.5 | 594 | 1.62 | 1.26 | 3.09 | 618x | 0.937 |

# Streaming causal codec (Macbook-Pro, 1 thread, trained=True)

- 40 s continuous stream (THINGS-EEG sub-01, 40 consecutive test epochs), encoded frame by frame (8 samples = 32 ms)
- encoder receptive field 27 samples; left-context buffer 40 samples (160 ms); algorithmic lookahead 28 ms
- online vs offline integer-code agreement: 1.00000
- encode time per 32 ms frame: median 0.178 ms, p99 0.188 ms (real-time factor 180x)
- modeled rate on this stream: 3596 bits/s (raw fp16: 252000 bits/s)

# Streaming causal codec (arch, 1 thread, trained=True)

- 40 s continuous stream (THINGS-EEG sub-01, 40 consecutive test epochs), encoded frame by frame (8 samples = 32 ms)
- encoder receptive field 27 samples; left-context buffer 40 samples (160 ms); algorithmic lookahead 28 ms
- online vs offline integer-code agreement: 0.99997
- encode time per 32 ms frame: median 0.314 ms, p99 0.404 ms (real-time factor 102x)
- modeled rate on this stream: 3596 bits/s (raw fp16: 252000 bits/s)
