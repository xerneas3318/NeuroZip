# grant/ — QBI mini-grant experiments

Code for the grant workstreams (see `../GRANT_PLAN.md`). Everything shares one
library so every comparison uses the same data views, judges, training loops
and metrics.

| file | workstream | what it does |
|---|---|---|
| `nzlab.py` | all | data (THINGS-EEG / THINGS-MEG), modality-agnostic `Codec` (standard, causal, progressive), `RVQCodec`, `DCTCodec`, judges (attention projector, NICE TSConv, linear), held-out classifier, training + evaluation |
| `exp_rd.py` | WS1 + WS2 | per subject x seed: lambda_rate sweep, fidelity vs NeuroZip (shared warm start), DCT baseline, 3 independent evaluators, per-query hits, per-channel/time error maps |
| `analyze_rd.py` | WS2 | matched-bitrate deltas, bits saved at equal retrieval (BD-rate style), bootstrap CIs over subjects, Wilcoxon, 10k-permutation spatial/N170 tests, figures |
| `exp_arch.py` | WS3 | multi-judge (img / txt / category / all / label-free feature matching), causal streaming codec, progressive nested-prefix codec, residual-VQ (RQ-VAE) bottleneck, capacity scaling, data scaling |
| `exp_pooled.py` | WS1 cross-subject + WS3 scale | subject-adapter judge, leave-one-subject-out codecs trained on 9 people, applied to the 10th |
| `exp_edge.py` | WS3 deployment | params, MACs, int8 size, single-thread CPU latency (PyTorch + ONNX Runtime fp32/int8), int8 bitstream agreement |
| `prep_meg.py` | WS4 | THINGS-MEG: fetch stimuli, compute CLIP features with the exact model the EEG release used (verified) |
| `fmri/` | WS4 | THINGS-fMRI transfer |
| `analyze_arch.py` | WS3 | tables for exp_arch / exp_pooled / exp_edge |
| `exp_feat.py` | WS3 | label-free feature matching vs CLIP-image judge vs fidelity, all subjects |
| `exp_vq.py` | WS3 | VQ-VAE (one codebook) vs RQ-VAE (residual codebooks) x fid / NZ / NZ-feat; fixed and entropy rate, codebook usage |
| `exp_hybrid.py` | WS3 | DCT base layer + learned NeuroZip residual layer (stronger fidelity backbone) |
| `analyze_hybrid.py` | WS3 | tables + paired tests for exp_hybrid / exp_vq -> `results/HYBRID_VQ_SUMMARY.md` |

## Protocol (every learned comparison)

1. Train the frozen judge(s) on the subject's train split (InfoNCE to CLIP).
2. Train a fidelity codec (MSE + lambda_rate x bpp) for E1 epochs.
3. Branch the same weights: fidelity-continued vs NeuroZip (+ lambda_task x (1 - cos(J(x_hat), CLIP))),
   E2 epochs each, same seed and steps. Only the task term differs.
4. Score reconstructions of the test set (200 concepts x 80 reps) on avg80 / avg4 /
   single-trial views with the training judge and three independent evaluators that
   never enter any codec loss (NICE TSConv, flatten-linear EEGProjectLayer,
   concept classifier trained on 60 raw test reps and scored on the 20 unseen reps).

Rate = modeled factorized-prior bits per stored single-trial sample (bpp);
ratio = 16 / bpp vs fp16. Rian's `tests/exp_priors.py` showed a range coder
realizes the modeled rate within 0.02 %.

## Reproduce (on a CUDA box)

```bash
python3 -m venv .venv && .venv/bin/pip install torch numpy scipy matplotlib huggingface_hub open_clip_torch onnx onnxruntime
.venv/bin/python scripts/dl_all.py                    # 10 EEG + 4 MEG subjects (~30 GB)
export NZ_DATA_ON_CPU=1                               # keep train sets in pinned RAM; lets jobs share a 12 GB GPU
.venv/bin/python grant/exp_rd.py --seeds 0 1          # WS1/WS2 main sweep
.venv/bin/python grant/exp_rd.py --subjects sub-01 sub-02 sub-03 sub-04 --c_lat 128 --e1 8 --e2 8 \
    --lams 0.15 0.015 0.0015 0.0003 --tag _wide --no_dct  # wide-rate sweep
.venv/bin/python grant/exp_arch.py                    # WS3 ablations
.venv/bin/python grant/exp_pooled.py                  # LOSO / subject adapters
.venv/bin/python grant/prep_meg.py && .venv/bin/python grant/exp_rd.py --modality meg --subjects sub-01 sub-02 sub-03 sub-04 --tag _meg
.venv/bin/python grant/exp_edge.py                    # CPU / int8 characterization
python grant/analyze_rd.py; RD_TAG=_wide python grant/analyze_rd.py; RD_TAG=_meg python grant/analyze_rd.py
.venv/bin/python grant/exp_feat.py sub-01 ... sub-10    # feature matching, all subjects
NZ_VQ_CONFIGS="VQ K256,RQ 16x2,VQ K4096,RQ 16x3,RQ 256x4" .venv/bin/python grant/exp_vq.py sub-01 ... sub-10
.venv/bin/python grant/exp_hybrid.py sub-01 ... sub-10  # needs exp_rd seed-0 judges
python grant/analyze_arch.py; python grant/analyze_hybrid.py
```

## Data facts worth knowing

* THINGS-EEG release epochs are **0–996 ms post-onset** (the file's `times`
  field has 300 entries from −200 ms, the stored array is the last 250).
  Earlier figures that labelled the axis from −200 ms were shifted by 200 ms.
* The release's "ViT-B-32" features are open_clip **ViT-B-32 laion2b_s34b_b79k**
  (cosine 0.98 to our recomputation; OpenAI weights give 0.02).
* THINGS-MEG (Haitao999/things-meg): 4 subjects, 271 sensors x 201 samples,
  19,848 train images (1 rep), 200 test images x 12 reps, no CLIP features shipped.
