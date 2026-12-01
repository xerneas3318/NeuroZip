# WS4 modality transfer: NeuroZip on THINGS-fMRI single-trial betas (full training set)

Scripts: `grant/fmri/` (download.sh, extract_zip.py, prep_fmri.py, exp_fmri.py, summarize.py, diag.py).
Per-run JSON: `grant/results/fmri/<subject>_s<seed>.json` (final protocol).
Earlier and sensitivity sweeps: `grant/results/fmri/e1_30/` (short warm start; `lamtask1/` = lambda_task 1.0).

## Data used

- **THINGS-data fMRI single-trial responses, table format** (Hebart et al. 2023; figshare 20492835,
  `betas_csv.zip`, 42.96 GB). The full zip was downloaded to archy `data_fmri_full/`, and
  `sub-0{1,2,3}_ResponseData.h5` (voxels x 9,840 trials, float32) plus the stimulus and voxel metadata were extracted.
- **Trials per subject:** 8,640 train trials (720 concepts x 12 images, each image shown once) and
  1,200 test trials (100 images x 12 repetitions). Catch trials are already excluded upstream.
  (The brief said "~8,740 training images"; the release has 8,640.)
- **Voxel selection:** the union of every ROI flagged in `VoxelMetadata.csv`: pRF-defined early and intermediate
  visual (V1, V2, V3, hV4, VO1/2, LO1/2, TO1/2, V3a/b), category-selective (EBA, FFA, OFA, STS, PPA, RSC, TOS, LOC)
  and IT. This gives **sub-01 12,098, sub-02 11,713, sub-03 8,820 voxels**; sub-03 has no STS ROI.
  Voxels are z-scored with train statistics.
- **CLIP targets: concept-level TEXT features, not image features.** The THINGS-EEG
  ViT-B/32 image-feature file covers 74% of the fMRI train images and **0% of the 100 fMRI test images**, and the
  THINGS images are password-protected. So every trial's target is the CLIP ViT-B/32 text embedding of
  "a photo of a {concept}". These are computed with open_clip `ViT-B-32 / laion2b_s34b_b79k`, which I identified
  as the checkpoint behind the THINGS-EEG feature file (cos 0.92 to 0.96 with its text features; the OpenAI
  checkpoint gives cos ~0). The test gallery is the 100 test concepts, so 100-way retrieval: chance top-1 1%, top-5 5%.
- **Target centering:** all targets are centered on the mean of the 720 train-concept embeddings and renormalized.
  See the "What went wrong first" section for why.

## Method (mirrors grant/exp_rd.py)

- **Codec (`LinResCodec`, hidden=0, i.e. a learned linear transform codec):** y = A x, x_hat = S round(y). It uses
  the *same* factorized Laplace prior, additive-uniform-noise proxy, rounding and rate accounting as `nzlab.Codec`,
  with c_lat = 256 latents. bpp = modeled bits / number of voxel values; ratio vs fp16 = 16 / bpp.
  A and S are initialized from the train PCA basis.
  - *Why not the 1D conv `Codec`:* voxel index has no stationary 1D neighbourhood structure for weight-shared
    convolutions.
  - *Why linear:* on the calibration subject a plain MLP codec lost to PCA at equal rate (8,640 samples vs 12k
    inputs overfit). A residual-MLP variant (hidden 512) was no better than the linear one on any metric
    (`diag.py` log).
- **Training judge (`mlp`):** Dropout -> Linear(D, 1024) -> LN -> GELU -> Dropout(0.5) -> Linear(512). Trained
  60 epochs with InfoNCE against the full gallery of unique train targets (720 concepts as classes, temp 0.05)
  and Gaussian input-noise augmentation (sigma = 1). It is frozen, and the task gradient flows through it.
- **Independent evaluators** (never in any loss; different architecture and seed):
  - `ridge`: closed-form dual ridge voxel -> CLIP; alpha chosen on a 10% held-out set of train *concepts*.
  - `lin`: Linear -> residual GELU MLP -> LN (LinearJudge family), seed + 200.
- **Sweep:** lambda_rate in {100, 30, 10, 3, 1, 0.3, 0.1}. For each lambda:
  - shared fidelity warm start, base = 150 epochs of MSE + lambda_rate * bpp from the PCA init;
  - branch into fid (+5 epochs, same loss) and nz (+5 epochs, + lambda_task * (1 - cos(J(x_hat), t))),
    lambda_task = 0.3, lr 2e-4, identical seeds.
- **Classical baseline:** PCA transform coding (keep k, uniform quantization at step x sd_k; rate = empirical
  entropy of the symbols on the test single trials, an optimistic adaptive-coder bound). This is the fMRI analogue
  of the EEG DCT baseline.
- **Test views:**
  - `single`: the 1,200 test trials, coded one by one. This is the stored unit, and bpp is measured here.
  - `avg4`, `avg12`: rep-means, coded.
  - `avg12_dec`: the mean of the 12 *decoded* single trials, i.e. what you can do with the stored single-trial
    codes.
- **Matched bitrate:** each nz point is compared with the fid curve of the same subject and seed, interpolated
  linearly in log-bpp at the nz bpp, then averaged over seeds.

## Headline (3 subjects x 3 seeds, 100-way retrieval, chance top-5 = 5%)

**At high compression (bpp < 0.02, i.e. more than 800x smaller than fp16), NeuroZip beats the fidelity codec at
matched bitrate on single trials under every evaluator:**

| evaluator | mean top-5 gain | NZ better in |
|---|---|---|
| ridge (independent) | +2.5 pp | 27/27 (subject, seed, lambda) points |
| lin (independent) | +1.8 pp | 20/27 |
| training judge | +3.1 pp | 27/27 |

The MSE cost is +0.004. Relative to fidelity this is large: for example at ~2,700x (lambda 30), single-trial
ridge top-5 is 0.150 vs 0.115 (sub-01), 0.153 vs 0.111 (sub-02) and 0.108 vs 0.075 (sub-03).

**On the mean of the 12 decoded single trials (`avg12_dec`), NZ wins almost everywhere:** +4.7 pp ridge top-5
over all matched points (18/19 seed-averaged points; 26/27 low-rate and 27/30 high-rate per-seed points).

**At lower compression (bpp >= 0.02, about 270x to 800x), the single-trial advantage disappears.** Fidelity is
ahead under ridge (-0.9 pp, NZ better in 10/30) and clearly ahead under the independent `lin` evaluator
(-4.5 pp, 1/30). So the honest claim is regime-specific: the task term helps when the bit budget is too small to
keep all the semantically relevant variance. At moderate rates it trades single-trial generality for a
concept-consistent signal that only pays off after averaging.

**Caveat on the baseline:** a classical PCA transform coder (empirical-entropy rate) is *better than both learned
codecs* at the lowest rates (< 0.007 bpp; for example sub-01 at 0.0044 bpp, ridge single 0.151 PCA vs 0.103 NZ
vs 0.078 fid). It is roughly on par from about 0.02 bpp up. NZ beats PCA on `avg12_dec` in the mid range (0.01 to
0.03 bpp) in 2 of 3 subjects. The learned transform is under-optimized at very low rates (rate pressure from a
PCA init), so "NZ > fid" there is a statement about matched training, not about the best achievable codec.
The PCA rate is an optimistic entropy bound measured on the test set itself.

## Judge ceiling (raw, uncompressed data; mean of 3 seeds)

| subject | seeds | voxels | single mlp t5 | single ridge t5 | single lin t5 | avg12 mlp t5 | avg12 ridge t5 | avg12 ridge t1 |
|---|---|---|---|---|---|---|---|---|
| sub-01 | 3 | 12098 | 0.270 | 0.283 | 0.176 | 0.667 | 0.527 | 0.200 |
| sub-02 | 3 | 11713 | 0.249 | 0.282 | 0.167 | 0.597 | 0.527 | 0.200 |
| sub-03 | 3 | 8820 | 0.210 | 0.225 | 0.138 | 0.530 | 0.420 | 0.143 |

The training judge (MLP) reaches 21% to 27% single-trial and 53% to 67% 12-rep-average top-5. The independent
ridge reaches 23% to 28% and 42% to 53%; it is the stronger single-trial decoder. The `lin` evaluator is weaker
(14% to 18%).

Note that the fidelity codecs at moderate rates *exceed* raw-data single-trial retrieval under the MLP judge
(about 0.31 vs 0.27 for sub-01). Rate-constrained coding acts as a denoiser on single-trial fMRI.

## Matched-bitrate table (fidelity interpolated at the NZ bpp, mean over 3 seeds)

Cells are NZ / fid@bpp (delta). `x vs fp16` = 16 / bpp. `-` means the NZ bpp falls outside the fidelity curve.

| subject | lambda_rate | NZ bpp | x vs fp16 | single mlp t5 (train judge) | single ridge t5 (indep) | single lin t5 (indep) | avg12_dec ridge t5 (indep) | single MSE |
|---|---|---|---|---|---|---|---|---|
| sub-01 | 100.0 | 0.0044 | 3625 | 0.111 / 0.072 (+0.039) | 0.103 / 0.078 (+0.025) | 0.096 / 0.079 (+0.017) | 0.190 / 0.136 (+0.054) | 0.900 / 0.898 (+0.003) |
| sub-01 | 30.0 | 0.0059 | 2710 | 0.168 / 0.121 (+0.047) | 0.150 / 0.115 (+0.035) | 0.153 / 0.114 (+0.040) | 0.297 / 0.224 (+0.073) | 0.855 / 0.853 (+0.003) |
| sub-01 | 10.0 | 0.0160 | 998 | 0.232 / 0.207 (+0.025) | 0.202 / 0.186 (+0.016) | 0.194 / 0.201 (-0.008) | 0.400 / 0.319 (+0.081) | 0.813 / 0.806 (+0.008) |
| sub-01 | 3.0 | 0.0267 | 599 | 0.261 / 0.282 (-0.021) | 0.233 / 0.244 (-0.011) | 0.222 / 0.269 (-0.047) | 0.477 / 0.402 (+0.074) | 0.774 / 0.766 (+0.008) |
| sub-01 | 1.0 | 0.0408 | 392 | 0.288 / 0.306 (-0.018) | 0.250 / 0.259 (-0.009) | 0.238 / 0.299 (-0.061) | 0.497 / 0.438 (+0.059) | 0.752 / 0.746 (+0.005) |
| sub-01 | 0.3 | 0.0534 | 299 | 0.311 / 0.311 (-0.000) | 0.259 / 0.269 (-0.010) | 0.251 / 0.311 (-0.061) | 0.490 / 0.460 (+0.030) | 0.742 / 0.738 (+0.004) |
| sub-01 | 0.1 | 0.0598 | 268 | 0.311 / 0.313 (-0.002) | 0.265 / 0.276 (-0.011) | 0.261 / 0.310 (-0.049) | 0.467 / 0.453 (+0.013) | 0.739 / 0.736 (+0.003) |
| sub-02 | 100.0 | 0.0046 | 3506 | 0.099 / 0.069 (+0.030) | 0.098 / 0.071 (+0.027) | 0.089 / 0.063 (+0.026) | 0.197 / 0.107 (+0.090) | 0.922 / 0.919 (+0.003) |
| sub-02 | 30.0 | 0.0059 | 2704 | 0.163 / 0.117 (+0.046) | 0.153 / 0.111 (+0.041) | 0.150 / 0.115 (+0.035) | 0.253 / 0.225 (+0.029) | 0.878 / 0.876 (+0.002) |
| sub-02 | 10.0 | 0.0198 | 807 | 0.205 / 0.193 (+0.011) | 0.197 / 0.175 (+0.022) | 0.172 / 0.182 (-0.011) | 0.347 / 0.293 (+0.054) | 0.842 / 0.831 (+0.012) |
| sub-02 | 3.0 | 0.0255 | 628 | 0.261 / 0.267 (-0.006) | 0.228 / 0.234 (-0.006) | 0.208 / 0.256 (-0.049) | 0.427 / 0.357 (+0.069) | 0.808 / 0.800 (+0.008) |
| sub-02 | 1.0 | 0.0399 | 401 | 0.279 / 0.301 (-0.022) | 0.249 / 0.257 (-0.008) | 0.237 / 0.289 (-0.052) | 0.460 / 0.398 (+0.062) | 0.788 / 0.782 (+0.005) |
| sub-02 | 0.3 | 0.0530 | 302 | 0.302 / 0.313 (-0.011) | 0.253 / 0.266 (-0.013) | 0.254 / 0.305 (-0.051) | 0.460 / 0.423 (+0.037) | 0.777 / 0.774 (+0.004) |
| sub-02 | 0.1 | 0.0598 | 268 | - | - | - | - | - |
| sub-03 | 100.0 | 0.0055 | 2914 | 0.062 / 0.052 (+0.010) | 0.059 / 0.051 (+0.009) | 0.057 / 0.052 (+0.005) | 0.093 / 0.050 (+0.044) | 0.892 / 0.891 (+0.001) |
| sub-03 | 30.0 | 0.0068 | 2344 | 0.115 / 0.075 (+0.040) | 0.108 / 0.075 (+0.033) | 0.109 / 0.073 (+0.035) | 0.197 / 0.149 (+0.047) | 0.844 / 0.842 (+0.002) |
| sub-03 | 10.0 | 0.0110 | 1459 | 0.156 / 0.127 (+0.029) | 0.153 / 0.133 (+0.020) | 0.150 / 0.132 (+0.018) | 0.303 / 0.252 (+0.052) | 0.805 / 0.802 (+0.003) |
| sub-03 | 3.0 | 0.0288 | 556 | 0.199 / 0.192 (+0.007) | 0.179 / 0.178 (+0.000) | 0.173 / 0.190 (-0.017) | 0.350 / 0.316 (+0.034) | 0.760 / 0.754 (+0.006) |
| sub-03 | 1.0 | 0.0495 | 323 | 0.214 / 0.223 (-0.008) | 0.195 / 0.206 (-0.010) | 0.181 / 0.210 (-0.030) | 0.347 / 0.352 (-0.005) | 0.733 / 0.728 (+0.005) |
| sub-03 | 0.3 | 0.0686 | 233 | 0.235 / 0.226 (+0.009) | 0.199 / 0.207 (-0.009) | 0.193 / 0.228 (-0.034) | 0.373 / 0.373 (+0.001) | 0.720 / 0.716 (+0.003) |
| sub-03 | 0.1 | 0.0793 | 202 | - | - | - | - | - |

## Context: PCA transform coding at the same bpp

| subject | lambda_rate | NZ bpp | single ridge t5 NZ / fid / PCA | avg12_dec ridge t5 NZ / fid / PCA | single MSE NZ / fid / PCA |
|---|---|---|---|---|---|
| sub-01 | 100.0 | 0.0044 | 0.103 / 0.078 / 0.151 | 0.190 / 0.136 / 0.287 | 0.900 / 0.898 / 0.830 |
| sub-01 | 30.0 | 0.0059 | 0.150 / 0.115 / 0.162 | 0.297 / 0.224 / 0.303 | 0.855 / 0.853 / 0.821 |
| sub-01 | 10.0 | 0.0160 | 0.202 / 0.186 / 0.212 | 0.400 / 0.319 / 0.330 | 0.813 / 0.806 / 0.787 |
| sub-01 | 3.0 | 0.0267 | 0.233 / 0.244 / 0.239 | 0.477 / 0.402 / 0.387 | 0.774 / 0.766 / 0.768 |
| sub-01 | 1.0 | 0.0408 | 0.250 / 0.259 / 0.256 | 0.497 / 0.438 / 0.425 | 0.752 / 0.746 / 0.752 |
| sub-01 | 0.3 | 0.0534 | 0.259 / 0.269 / 0.265 | 0.490 / 0.460 / 0.448 | 0.742 / 0.738 / 0.742 |
| sub-01 | 0.1 | 0.0598 | 0.265 / 0.276 / 0.268 | 0.467 / 0.453 / 0.454 | 0.739 / 0.736 / 0.738 |
| sub-02 | 100.0 | 0.0046 | 0.098 / 0.071 / 0.148 | 0.197 / 0.107 / 0.241 | 0.922 / 0.919 / 0.851 |
| sub-02 | 30.0 | 0.0059 | 0.153 / 0.111 / 0.161 | 0.253 / 0.225 / 0.263 | 0.878 / 0.876 / 0.843 |
| sub-02 | 10.0 | 0.0198 | 0.197 / 0.175 / 0.224 | 0.347 / 0.293 / 0.389 | 0.842 / 0.831 / 0.807 |
| sub-02 | 3.0 | 0.0255 | 0.228 / 0.234 / 0.241 | 0.427 / 0.357 / 0.395 | 0.808 / 0.800 / 0.799 |
| sub-02 | 1.0 | 0.0399 | 0.249 / 0.257 / 0.261 | 0.460 / 0.398 / 0.404 | 0.788 / 0.782 / 0.785 |
| sub-02 | 0.3 | 0.0530 | 0.253 / 0.266 / 0.269 | 0.460 / 0.423 / 0.409 | 0.777 / 0.774 / 0.777 |
| sub-02 | 0.1 | 0.0598 | - | - | - |
| sub-03 | 100.0 | 0.0055 | 0.059 / 0.051 / 0.126 | 0.093 / 0.050 / 0.211 | 0.892 / 0.891 / 0.814 |
| sub-03 | 30.0 | 0.0068 | 0.108 / 0.075 / 0.142 | 0.197 / 0.149 / 0.245 | 0.844 / 0.842 / 0.808 |
| sub-03 | 10.0 | 0.0110 | 0.153 / 0.133 / 0.172 | 0.303 / 0.252 / 0.312 | 0.805 / 0.802 / 0.792 |
| sub-03 | 3.0 | 0.0288 | 0.179 / 0.178 / 0.193 | 0.350 / 0.316 / 0.346 | 0.760 / 0.754 / 0.755 |
| sub-03 | 1.0 | 0.0495 | 0.195 / 0.206 / 0.205 | 0.347 / 0.352 / 0.359 | 0.733 / 0.728 / 0.735 |
| sub-03 | 0.3 | 0.0686 | 0.199 / 0.207 / 0.209 | 0.373 / 0.373 / 0.365 | 0.720 / 0.716 / 0.722 |
| sub-03 | 0.1 | 0.0793 | - | - | - |

## Summary of deltas (NZ minus fid@matched bpp)

Subject rows: seed-averaged points. `ALL bpp...` rows: every (subject, seed, lambda) point in that rate regime.

| subject | n | single mlp t5 (train judge) | single ridge t5 (indep) | single lin t5 (indep) | avg12_dec ridge t5 (indep) | single MSE |
|---|---|---|---|---|---|---|
| ALL | 19 | +0.011 (11/19 >0) | +0.007 (10/19 >0) | -0.015 (7/19 >0) | +0.047 (18/19 >0) | +0.005 (19/19 >0) |
| ALL bpp<0.02 (>800x) | 27 | +0.031 (27/27 >0) | +0.025 (27/27 >0) | +0.018 (20/27 >0) | +0.058 (26/27 >0) | +0.004 (27/27 >0) |
| ALL bpp>=0.02 | 30 | -0.007 (8/30 >0) | -0.009 (10/30 >0) | -0.045 (1/30 >0) | +0.037 (27/30 >0) | +0.005 (30/30 >0) |
| sub-01 | 7 | +0.010 (3/7 >0) | +0.005 (3/7 >0) | -0.024 (2/7 >0) | +0.055 (7/7 >0) | +0.005 (7/7 >0) |
| sub-02 | 6 | +0.008 (3/6 >0) | +0.010 (3/6 >0) | -0.017 (2/6 >0) | +0.057 (6/6 >0) | +0.006 (6/6 >0) |
| sub-03 | 6 | +0.014 (5/6 >0) | +0.007 (4/6 >0) | -0.004 (3/6 >0) | +0.029 (5/6 >0) | +0.004 (6/6 >0) |

Sensitivity check, from the earlier short-warm-start protocol (e1 = 30, which only reaches 0.03 to 0.08 bpp;
`e1_30/`): with lambda_task 0.3 the mean deltas over 20 points were ridge single +0.007, `lin` -0.021 and ridge
avg12_dec +0.047. With lambda_task 1.0 (`e1_30/lamtask1/`) they were +0.007, -0.018 and +0.062. The same
qualitative picture holds.

## What went wrong first (and why the protocol looks the way it does)

All of this calibration was done on **sub-01 only**. sub-02 and sub-03 were run once, with the frozen protocol.

1. **The plain MLP codec lost to PCA, and NZ hurt everything.** With raw CLIP text targets and lambda_task 3,
   the NZ codec *lowered* even the training judge's test retrieval (0.27 -> 0.14) and collapsed `lin` to about
   0.05.
2. **Diagnosis 1: hubness.** NZ test cosine-to-target was 0.57 (raw data: 0.12) while retrieval fell. The
   "a photo of a X" embeddings share a large common component (mean pairwise cos 0.63), so maximizing raw cosine
   rewards emitting that shared direction for every trial. **Fix:** center the targets on the train-concept mean.
3. **Diagnosis 2: memorization.** NZ reached 100% 720-way train-concept retrieval but failed on test. With
   D (9k to 12k voxels) > N (8,640 trials), even a *linear* codec can separate the train concepts and emit the
   judge-pleasing pattern. These did **not** fix it: cross-fitted (out-of-fold) judges, a noise-augmented judge
   alone, decoder-only fine-tuning, and input-noise augmentation.
   **What worked:** a short task branch (5 epochs at lr 2e-4) from the shared warm start. This is the same
   structure as the EEG protocol (base -> branch), with a shorter branch.
4. **Fidelity baseline strength:** the warm start was lengthened from 30 to 150 epochs. The criterion was
   fidelity-vs-PCA on sub-01, not NZ outcome. This lets the learned codecs reach low rates and stay close to PCA
   from about 0.01 bpp up.

The full calibration logs are on archy in `logs/fmri_calib*.log` and `logs/fmri_diag.log`, and the calibration
JSON is in `grant/results/fmri_calib/`. That calibration output was not copied back.

## Caveats

- **Concept-level, not image-level, semantics.** Targets and gallery are CLIP *text* embeddings of concept
  names. All 100 test concepts also appear among the 720 train concepts; the test *images* and trials are new.
  So this is seen-concept / new-image retrieval, not zero-shot retrieval.
- **Small test set.** 100 queries for the rep-averaged views give a per-point SE of about 5 pp. The single-trial
  view has 1,200 queries (SE about 1.2 pp, but trials within an image are correlated). The claims rest on sign
  consistency across subjects, seeds and lambdas, not on per-point significance.
- **Mismatched rate accounting.** The learned-codec rate is the modeled factorized-prior rate (as in nzlab). The
  PCA rate is the empirical entropy on the evaluation set, which is optimistic for PCA.
- **Regime dependence.** The independent `lin` evaluator prefers fidelity at moderate rates. NZ's single-trial
  benefit is a high-compression effect.
- **Data scale.** 8,640 single trials per subject is about 8x fewer training trials than THINGS-EEG
  (16,540 images x 4 reps). That is why the task term overfits easily and needs a short branch.
- **Calibration on sub-01.** sub-01's numbers are optimistically selected; sub-02 and sub-03 are clean
  replications and show the same pattern.
