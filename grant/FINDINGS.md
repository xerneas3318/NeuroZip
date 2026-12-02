# NeuroZip grant: first-pass results across workstreams 1–4

Branch `grant-ws` (built on Rian's `rian-2`). Everything here is reproducible from `grant/`
(see `grant/README.md`). Full generated tables: `grant/results/RD_SUMMARY.md` (EEG, 10 subjects),
`RD_SUMMARY_meg.md`, `RD_SUMMARY_wide.md`, `ARCH_SUMMARY.md`, `fmri/FMRI_RESULTS.md`.
Figures: `grant/figures/`.

## TL;DR

1. **The core claim holds on all 10 THINGS-EEG subjects, on single trials, under three independent
   decoders that never touched the codec's loss.** At matched bitrate NeuroZip beats a
   same-architecture fidelity codec in 10/10 subjects at every rate (Wilcoxon p = 0.002, the minimum
   for n = 10; 2–3 seeds): single-trial top-5 +5.5 to +5.9 pts under a NICE decoder, +5.6 to +6.0 under
   a linear decoder, and +9.6 to +9.7 pts top-1 under a held-out concept classifier.
2. **It also beats classical transform coding (DCT), which is the baseline a reviewer will ask for.**
   On single trials, a DCT codec needs **1.8–3.5× the bits** to match NeuroZip under the NICE decoder
   (2.6–5.6× under the held-out classifier),
   10/10 subjects. The advantage is largest at the lowest rates (~230×) and shrinks with rate.
3. **There is an honest boundary.** If you decode all 80 stored trials and *average* them,
   DCT catches up under the NICE decoder at ~0.11 bpp and overtakes NeuroZip at ~0.17 bpp
   (−4.8 pts, 0/10). NeuroZip's edge is a single-trial / low-rate edge.
4. **It transfers to THINGS-MEG** (4 subjects, 4/4): NICE +7.7 to +8.2 pts over fidelity, and DCT
   needs 1.5–3.8× the bits. **fMRI is weaker**: NeuroZip helps on averaged decoded trials and at
   >800× compression, but a PCA coder is as good or better on single trials.
5. **Label-free training works and is the best variant tested.** Matching the judge's embedding of the
   *original* epoch (no stimulus labels needed when compressing) beat the labelled CLIP-image loss in
   **10/10 subjects** under every independent evaluator (NICE +0.9, linear +1.5, classifier +3.2 pts,
   p = 0.002; it spends ~30% more rate, which the flat rate curve doesn't account for on the classifier).
   It also resists judge gaming (item 7). That matters for WS5: a lab can compress unlabelled recordings.
6. **Edge to scale:** a 35k-parameter (46 KB int8) codec keeps nearly all of the benefit; it encodes
   1 s of 63-channel EEG in 0.08 ms on one Apple M4 core. A causal streaming variant (28 ms lookahead)
   keeps the effect and reproduces offline bitstreams frame by frame. A residual-VQ (RQ-VAE style)
   NeuroZip reaches **~1000×** while keeping ~71% of raw single-trial decodability (NICE, 3 subjects).
   VQ-VAE vs RQ-VAE at matched bits is a tie (10 subjects). Fixed-length RQ codes (no entropy model)
   match the entropy-coded scalar codec at ~245× and, with feature matching, exceed raw classifier accuracy.
7. **The judge can be gamed, and label-free feature matching fixes it.** Training through a NICE judge with
   the CLIP-target loss collapsed independent decodability on one subject while raising its own score.
   The same judge with feature matching gave the best results on every independent evaluator.
   Independent evaluators (including a different-seed copy of the judge) are mandatory.
8. **A claim in the proposal needs correcting.** "Preserved signal localized to the N170 window
   (p < 0.001)" does not replicate. The hackathon figure used a time axis shifted by 200 ms (the release's
   epochs are 0–996 ms post-onset), and on single trials across 10 subjects the effect is a gradual shift
   of fidelity toward the first ~300 ms (strongest ~80–130 ms), not an N170-specific effect. The
   occipito-parietal *spatial* preference does replicate strongly (10/10 subjects, Fisher p ≈ 1e-26).
9. **A DCT base layer plus a NeuroZip residual layer gets the best of both.** The weak point of the
   learned codec was fidelity (MSE ~0.72 vs DCT ~0.35). Keeping a coarse DCT layer and training only a
   NeuroZip residual on top gives, at 0.14 bpp (~113×), MSE 0.43 with NICE 20.0 / classifier 23.3. That
   beats every pure NZ point on all three metrics (best 0.72 / 19.6 / 22.5, 10/10 subjects lower MSE and
   higher NICE). Against DCT at the same rate it is +3.0 NICE and +10.9 classifier points (10/10), for
   +0.08 MSE. The fidelity-only residual gains nothing over DCT, so the task term is doing the work.
   It replicates with a second codec seed (NICE 20.1 / clf 22.2; NZ − fid +2.2 to +5.3 NICE, 10/10).
   **Best configuration so far:** a fixed-length RQ residual plus a decoder-side post-filter that sees the
   DCT layer. With feature matching it gives NICE 20.6, clf 25.6, MSE 0.43 at a fixed 0.138 bpp (~116×).
   That is the same task score as the entropy-coded residual at 20% fewer bits, and +3.6 NICE / +14.1 clf
   over DCT at matched rate (10/10). A 35k-parameter residual keeps ~93% of the gain.
   **Its rate curve:** with one 8-bit codebook stage (0.089 bpp, ~180×) it matches DCT's MSE at the same rate
   (+0.006) and adds +4.4 NICE / +13 clf (10/10). At 0.105 bpp (~150×) its classifier accuracy (24.0) exceeds
   DCT's best grid point (22.4 at 0.52 bpp), i.e. **≥ 5× fewer bits for the same decodability**.
   **With a coarser base (DCT keep 8, ≈ 0–4 Hz) + 2 RQ stages, 0.068 bpp (235×), it dominates DCT on every
   axis at the same rate:** MSE −0.051 (10/10), NICE +7.1 (10/10), clf +15.3 (10/10). NICE 20.1 vs ~21.6
   for uncompressed single trials. Replicated with a second codec seed (≤ 0.6 NICE per subject).
   Pushing further, a keep-4 base (≈ 0–2 Hz) + 2 RQ stages at **0.049 bpp (325×)**: NICE 19.3, clf 21.1 (raw ~22),
   MSE −0.135 vs DCT, NICE +9.6, clf +16.4 (all 10/10). At **484×**: NICE 17.6, clf 15.1. The DCT grid's
   lowest point (0.041 bpp) reaches NICE 7.7 / clf 3.4. The 235× result replicates with a second codec seed
   (per-subject ΔNICE −0.3 to +0.3). **It transfers to MEG:** keep-8 base + 2 RQ stages at 318×: MSE −0.169,
   NICE +8.3, linear +4.5 vs DCT (4/4 subjects).
10. **The hybrid works on people it was never trained on.** Trained on 9 subjects and applied to the
   10th (no data or judge from the held-out person; 10 folds, ~240×), it beats DCT at the same rate on
   NICE +5.1, linear +5.0, classifier +9.8 (all 10/10, p = 0.002) and MSE −0.049 (9/10). That keeps ~70% of
   the within-subject gain. Doubling the pooled data (16k epochs per subject) raises that to ~77% and makes
   every metric 10/10, including MSE. More pooled data keeps helping. At 325× (keep-4 base) the cross-subject
   codec beats DCT by NICE +7.0, clf +11.6, MSE −0.130, all 10/10. Pooled training is a realistic deployment
   path: one codec per montage, not per person.

## What changed in the protocol (vs the hackathon / rian-2)

| issue | before | now |
|---|---|---|
| judges | one 12-epoch judge (39% avg80 top-5) | attention judge 50.6%, plus NICE (55.7%) and linear (57.9%) as *independent* evaluators; our NICE reproduces the published NICE numbers (15.6/42.8 top-1/5) |
| baselines | same-arch fidelity codec only | + classical DCT transform codec (Pareto envelope over a 10-point grid) |
| rate | modeled bpp on 80-trial averages | modeled bpp on the stored unit (single trials); rian-2 showed a range coder realizes it within 0.02% |
| averaged views | compress the average | also **compress-then-average** (decode stored trials, then average): what an archive actually yields |
| statistics | pooled means | per-subject paired effects, 95% bootstrap CIs over subjects, Wilcoxon, wins/10, 10k-permutation tests |
| data facts | epoch axis −200..800 ms; "ViT-B/32" | axis is **0..996 ms**; features are open_clip ViT-B/32 **laion2b_s34b_b79k** (verified) |

## WS1 + WS2: 10 subjects, matched bitrate (seeds 0+1 on all 10, seed 2 on 5; seeds averaged per subject)

Single-trial view (16,000 queries per subject, 200-way, chance top-5 2.5%).

| rate | ratio vs fp16 | metric | fidelity | NeuroZip | Δ (95% CI) | wins |
|---|---|---|---|---|---|---|
| 0.069 bpp | 231× | NICE top-5 | 13.2 | 19.2 | +5.9 (+5.5, +6.3) | 10/10 |
| | | linear top-5 | 12.4 | 18.5 | +6.0 (+5.5, +6.5) | 10/10 |
| | | held-out classifier top-1 | 8.7 | 18.4 | +9.7 (+7.3, +12.3) | 10/10 |
| 0.116 bpp | 138× | NICE top-5 | 14.1 | 19.6 | +5.5 (+5.1, +5.8) | 10/10 |
| | | linear top-5 | 13.2 | 18.9 | +5.7 (+5.2, +6.1) | 10/10 |
| | | held-out classifier top-1 | 9.9 | 19.5 | +9.6 (+7.2, +12.3) | 10/10 |
| 0.171 bpp | 93× | NICE top-5 | 14.3 | 19.8 | +5.5 (+5.0, +5.9) | 10/10 |
| | | held-out classifier top-1 | 10.1 | 19.7 | +9.6 (+7.1, +12.2) | 10/10 |

Wilcoxon p = 0.002 everywhere (minimum for n = 10). Seed reproducibility: NICE gain at 138× is
+5.5 (seed 0), +5.6 (seed 1), +5.4 (seed 2, 5 subjects); 25/25 subject×seed runs positive.

Uncompressed ceilings (single trial): NICE 21.9%, linear 16.9%, classifier 20.0%. NeuroZip at 231×
keeps 88% of NICE's raw single-trial retrieval and *exceeds* raw under the linear decoder (18.5 vs 16.9;
denoising).
Fidelity never catches up at any rate it can reach: NeuroZip's cheapest point beats the best fidelity
point in 10/10 subjects. Cost: single-trial MSE +5–8% (R² 0.27 → 0.23).

**vs DCT (single trial):** NICE +6.3 / +3.8 / +2.4 pts at the three rates (10/10 each); held-out
classifier +12.3 / +10.4 / +7.1 (10/10). DCT bits needed to match NeuroZip: NICE 3.5× / 2.5× / 1.8×,
classifier 5.6× / 3.6× / 2.6×.

**Compress-then-average (80 decoded trials averaged), NICE top-5:** NeuroZip vs fidelity +10.3 to +11.4
(10/10). NeuroZip vs DCT: +3.1 (8/10) at 0.07 bpp, +0.7 (3/10) at 0.12, **−4.8 (0/10) at 0.17**.
On 4-trial averages NeuroZip still beats DCT 9–10/10 at every rate.

Figure: `figures/rd_curves.png`.

### Where the preserved signal is (10,000-permutation tests, 10 subjects)

- **Spatial, single trials:** NeuroZip reconstructs the 13 occipito-parietal channels relatively better
  than the other 50 in **10/10 subjects at every rate** (Fisher p 3e-27 to 4e-26). On compressed
  80-trial averages there is no spatial preference (0–1/10).
- **Temporal, single trials (`post_temporal.py`, `figures/temporal.png`):** NeuroZip's relative error
  rises steadily across the epoch; it keeps the first ~300 ms best. Window tests: 80–130 ms
  Fisher p 2e-8 to 5e-6 (5–7/10 subjects individually); N170 150–200 ms Fisher p 0.002–0.016 but 0–1/10
  individually; 300–500 ms and the hackathon's actual window (350–400 ms post-onset) p ≈ 0.6.
  Random-window nulls are confounded by the ramp, so read this as "fidelity is shifted toward the early
  evoked response", not as an N170-specific effect.

### Label-free feature matching, all 10 subjects (`exp_feat.py`, λ=0.15, single trial)

| objective | bpp | NICE | linear | classifier | attention #2 (diff. seed) | NICE, 80 decoded trials averaged |
|---|---|---|---|---|---|---|
| fidelity | 0.092 | 13.6 | 12.8 | 10.2 | 12.3 | 36.1 |
| CLIP-image loss | 0.113 | 19.5 | 18.8 | 22.6 | 21.9 | 47.8 |
| **feature matching (no labels)** | 0.148 | **20.4** | **20.3** | **25.8** | **23.0** | **50.5** |

Feature matching vs CLIP-image: 10/10 subjects on every single-trial evaluator (p = 0.002); 8/10 on the
averaged view. Rate caveat as noted above.

### Judge-swap control: the judge can be gamed (`diag/swap_judge.py`)

Training NeuroZip *through the NICE decoder* instead of the attention projector (λ=0.15), then scoring
with the now-independent attention, linear and classifier evaluators:

| subject | codec | NICE (now the training judge) | attention | linear | classifier |
|---|---|---|---|---|---|
| sub-01 | fidelity | 11.5 | 9.6 | 10.3 | 4.7 |
| sub-01 | NZ via NICE | 17.6 | 11.2 | 14.0 | 8.2 |
| sub-05 | fidelity | 11.1 | 10.1 | 10.9 | 5.9 |
| sub-05 | NZ via NICE | 14.1 | **3.4** | **7.5** | **1.2** |

On sub-05 the codec raised its own judge's score while destroying what every other decoder can read:
adversarial gaming of a small BatchNorm conv judge. The attention-projector judge never did this
(10/10 subjects improve under all three independent evaluators).

**Fix (`diag/robust_judge.py`, λ=0.15):** same NICE judge, three objectives, plus a *second* NICE decoder
with a different seed as an extra independent evaluator.

| subject | training objective | bpp | NICE (judge) | NICE #2 (indep.) | attention | linear | classifier |
|---|---|---|---|---|---|---|---|
| sub-05 | fid | 0.076 | 10.9 | 10.9 | 10.5 | 10.5 | 6.8 |
| sub-05 | via_nice | 0.093 | 11.4 | 6.9 | 2.7 | 5.5 | 1.0 |
| sub-05 | via_nice_feat | 0.147 | 17.4 | 17.5 | 18.3 | 16.7 | 18.8 |
| sub-05 | via_attn+nice | 0.096 | 16.7 | 16.5 | 17.9 | 14.1 | 13.4 |
| sub-01 | fid | 0.114 | 11.6 | 11.6 | 10.1 | 10.4 | 5.0 |
| sub-01 | via_nice | 0.127 | 17.3 | 17.4 | 12.6 | 14.1 | 8.8 |
| sub-01 | via_nice_feat | 0.172 | 17.8 | 17.9 | 16.6 | 17.0 | 13.7 |
| sub-01 | via_attn+nice | 0.135 | 17.2 | 17.4 | 18.8 | 15.8 | 12.8 |

- CLIP-target loss through NICE: gaming reproduces on sub-05, and the second NICE (same architecture,
  different seed) also collapses (6.9), so the codec exploits the specific judge weights, not the
  architecture family.
- **Label-free feature matching through the same NICE judge removes the gaming entirely** and is the best
  objective on both subjects under every independent evaluator (sub-05: attention 18.3, linear 16.7,
  classifier 18.8 vs fidelity 10.5 / 10.5 / 6.8). It does spend more rate at the same λ (0.147 vs 0.093 bpp),
  but fidelity tops out at ~13–14% NICE at any rate in the 10-subject sweep, so rate does not explain the gap.
- An attention+NICE ensemble also prevents the collapse, but is weaker than feature matching.

Recommendation: make feature matching (or a judge ensemble) the default objective and always report a
same-architecture different-seed judge as a gaming check.

## WS3: architecture and deployment range

All vs their own fidelity control at matched training. Mean of 3 subjects (sub-01/03/06), single trial;
"NICE / lin / clf" = independent evaluators (top-5, top-5, top-1). Uncompressed EEG: 21.0 / 16.8 / 21.7.

| extension | result |
|---|---|
| **multi-judge** (λ=0.05) | fidelity 13.9 / 13.0 / 9.9; CLIP-image judge 18.9 / 18.4 / 20.5; CLIP-text 18.4 / 17.0 / 18.3; img+txt+category 19.1 / 18.7 / 21.3; **label-free feature matching 19.5 / 19.8 / 23.6**. Feature matching spends slightly more rate at equal λ (0.198 vs 0.174 bpp) but still beats the image judge run at 0.236 bpp. The 1,654-way category-classifier judge had **zero effect** (identical to fidelity) because it never trained: chance accuracy on its own training epochs (0.1%), loss = ln 1654, and ~10⁴× less input gradient than the image judge (`diag/cls_gradient.py`). Retested with a scaled cosine head (`diag/cls_fixed.py`): it still cannot decode 1,654 concepts from single train trials (0.12% vs 0.06% chance), and now that it passes gradient it *hurts* (NICE 9.9 vs fidelity 11.8; img+cls 15.1 vs img alone ~16.9). Lesson: a judge must actually decode its target from single trials. A continuous CLIP target works where 1,654-way categories don't. |
| **causal streaming** (λ=0.005) | NICE 17.4 vs causal fidelity 8.8, clf 17.3 vs 3.2 (non-causal NZ 18.8 / 20.2). Online frame-by-frame encoding with a 160 ms context buffer reproduces the offline integer codes (100% on M4, 99.997% on x86), 0.18 ms per 32 ms frame on one M4 core. |
| **progressive** (one nested bitstream) | decode 4/8/16/32 of 32 latent channels: NICE 16.2 / 17.8 / 17.8 / 17.8 at 0.043–0.145 bpp (fidelity 9.4 → 11.9). Half the bits reach full quality: the task term puts the meaning in the coarse prefix. |
| **residual VQ (RQ-VAE style)** | depth 1 (0.016 bpp, ~1000×): NICE 15.0 vs fidelity-RVQ 8.6, clf 11.0 vs 3.3; depth 2 (485×): 17.0 / 16.0, already ≈ the scalar codec at 0.17 bpp. Discrete residual codes are the route to >500×. |
| **capacity** (hidden 16→256) | 35k → 4.4M params: NICE 17.7 → 18.9, clf 17.8 → 20.0 (fidelity 12.2 → 13.2). A 35k-parameter codec keeps ~94% of the full model's task score. |
| **training-set size** | 4k epochs: NZ 11.1 vs fid 11.9 (no benefit, slightly worse); 16k: 16.7 vs 13.0; 66k: 18.8 vs 13.8. The task term needs data (the fMRI agent hit the same memorization wall). |
| **higher-capacity latent** (128 ch, stopped after 2 subjects) | rate rises to 0.86 bpp but single-trial MSE stays ≈0.72; NZ retrieval is flat from 0.12 to 0.79 bpp. The decodable content fits in ~0.06–0.15 bpp. |

### VQ-VAE vs RQ-VAE codebooks (`exp_vq.py`, `results/vq/`, `results/HYBRID_VQ_SUMMARY.md`)

Same codec body, discrete bottleneck only (EMA codebooks, dead-code reset). One fidelity warm start
per config, then three branches with identical steps: **fid** (MSE only), **nz** (CLIP-image judge,
λ_task 3.0), **nz_feat** (label-free feature matching). Rate is fixed-length (log2 K bits per latent
step per stage), with no entropy model. Compression = 16 / bpp vs fp16. Single trial, mean of **10 subjects**
(5 configs; sub-01/03/06 also ran VQ K16, RQ 64×2, RQ 256×2: see `results/vq/`). Paired Wilcoxon over subjects.

| codebook | bits/step | bpp | ratio | fid NICE / lin / clf | nz NICE / lin / clf | nz_feat NICE / lin / clf |
|---|---|---|---|---|---|---|
| VQ K=256 | 8 | 0.016 | ~980× | 8.4 / 8.0 / 3.4 | 15.1 / 13.8 / 11.4 | 15.8 / 14.7 / 12.9 |
| RQ 16×2 | 8 | 0.016 | ~980× | 8.3 / 7.7 / 3.1 | 15.1 / 13.7 / 11.5 | 15.9 / 14.7 / 13.2 |
| VQ K=4096 | 12 | 0.024 | ~655× | 9.7 / 9.2 / 4.6 | 16.5 / 15.3 / 13.9 | 17.2 / 16.5 / 16.1 |
| RQ 16×3 | 12 | 0.024 | ~655× | 9.1 / 8.6 / 4.0 | 16.3 / 15.3 / 13.9 | 17.5 / 16.5 / 16.0 |
| RQ 256×4 | 32 | 0.065 | ~245× | 12.1 / 11.4 / 7.5 | 18.8 / 18.1 / 20.6 | **19.6 / 19.3 / 23.8** |

Sub-01/03/06 only: VQ K=16 (4 bits, ~2000×) nz_feat 12.4 / 11.7 / 6.2 vs fid 6.8 / 6.6 / 2.0.
RQ 64×2 nz_feat 16.6 / 16.0 / 13.9. RQ 256×2 (~490×) nz_feat 17.3 / 17.1 / 16.6.
For reference, the entropy-coded scalar NZ codec on all 10 subjects: 19.0 / 18.5 / 21.1 at 0.070 bpp.
Raw: about 21 / 17 / 22.

- **The task term dominates the quantizer choice.** nz − fid is +6.6 to +7.2 NICE and +8 to +13 classifier
  points for every codebook, **10/10 subjects, p = 0.002** each. Feature matching adds a further ~0.8 NICE
  and 1.5–3 classifier points at identical fixed rate, so the rate caveat of item 5 does not apply here.
- **VQ vs RQ at matched bits is a tie under the task loss.** RQ 16×2 − VQ 256: nz ±0.0 NICE (p = 1.0),
  nz_feat +0.1 (p = 0.63). RQ 16×3 − VQ 4096: nz −0.1 (p = 0.49), nz_feat +0.2 (p = 0.28). The one
  significant difference is fidelity-only at 12 bits, where a single 4096 codebook is 0.6 NICE better
  (p = 0.03). RQ's advantages are engineering ones: 32–48 codewords instead of 256–4096, and a natural
  progressive bitstream (depth).
- **Discrete codes match the scalar codec without an entropy model.** RQ 256×4 nz at 0.065 bpp reaches
  18.8 / 18.1 / 20.6, essentially the scalar NZ point at the same rate. With feature matching it reaches
  19.6 / 19.3 / 23.8, above the scalar codec on all three. Entropy coding the indices would save only 2–8%:
  every codeword is used and usage is near-uniform (`bpp_entropy` vs `bpp_fixed`).
- **The extreme-rate regime.** At ~980× (8 bits per 32 ms latent step), NZ holds 15–16 NICE: above the
  best *scalar fidelity* codec at any rate (14.3) and above DCT at 4.5× the bits. Fidelity-only VQ is at 8.4.
- Caveat: an out-of-memory kill interrupted sub-05 and sub-10 after 3 of 5 configs. RQ 16×3 and RQ 256×4
  for those two were rerun with freshly retrained judges (same seeds, not bit-identical on GPU).

### Hybrid backbone: DCT base layer + NeuroZip residual layer (`exp_hybrid.py`, `results/hybrid/`)

A fixed DCT codec (keep the lowest 16 or 32 DCT coefficients per channel, step 2.0, entropy-coded) carries the waveform.
A learned codec (same body as the main sweep) encodes only the residual x − dct(x); the decoder outputs
dct(x) + dec(code), and the loss is applied to the full reconstruction. Rate = DCT base entropy + residual
modeled rate. Judges are the main sweep's seed-0 judges. **10 subjects**, single trial.

| variant | bpp | MSE | NICE | lin | clf |
|---|---|---|---|---|---|
| DCT keep 16 alone | 0.073 | 0.498 | 13.7 | 11.7 | 7.0 |
| + residual fid (λ 0.5) | 0.123 | 0.408 | 16.0 | 14.0 | 12.5 |
| **+ residual NZ (λ 0.5)** | **0.141** | **0.428** | **20.0** | 17.9 | **23.3** |
| + residual NZ feat (λ 0.5) | 0.172 | 0.437 | 20.6 | 18.7 | 25.1 |
| + residual NZ feat (λ 0.05) | 0.272 | 0.404 | 20.8 | 18.7 | 25.8 |
| DCT keep 32 alone | 0.147 | 0.449 | 16.0 | 14.2 | 13.3 |
| + residual NZ (λ 0.5) | 0.191 | 0.415 | 19.7 | 17.2 | 22.3 |
| pure learned fid (best) | 0.148 | 0.664 | 14.3 | 13.3 | 11.1 |
| pure learned NZ (λ 0.05) | 0.169 | 0.717 | 19.6 | 18.9 | 22.5 |

Matched-rate deltas per subject (hybrid minus the curve at the hybrid's own bpp):

| hybrid point | vs DCT envelope: ΔMSE / ΔNICE / Δclf | vs pure NZ: ΔMSE / ΔNICE / Δclf |
|---|---|---|
| DCT16 + fid residual (0.12 bpp) | +0.035 / −0.4 (4/10) / +3.0 (9/10) | −0.32 / −3.4 / −9.8 |
| **DCT16 + NZ residual (0.14 bpp)** | +0.077 / **+3.0 (10/10)** / **+10.9 (10/10)** | **−0.29 (10/10) / +0.6 (10/10)** / +0.9 (6/10) |
| DCT16 + NZ-feat residual (0.17 bpp) | +0.107 / +2.7 (10/10) / +10.3 (10/10) | −0.28 (10/10) / +1.0 (10/10) / +2.6 (8/10) |
| DCT32 + NZ residual (0.19 bpp) | +0.093 / +1.4 (10/10) / +6.5 (10/10) | −0.30 (10/10) / +0.2 (5/10) / −0.3 (5/10) |

- **The weak-fidelity problem is mostly solved.** The hybrid's MSE (0.40–0.44) is 0.3 lower than the
  pure learned codec (10/10 subjects) and within 0.08–0.11 of DCT at the same rate. Its task scores stay
  at or above pure NeuroZip. It is no longer a trade between "looks like the signal" and "decodes like the
  signal".
- **The gain is the task term, not the architecture.** A fidelity-trained residual on the same DCT base
  is ≈ DCT on NICE (−0.4) and only modestly better on the classifier. The NZ residual adds +3 NICE and
  +11 classifier points over DCT at matched rate, 10/10 subjects.
- **A coarser base is better.** Keep-16 (≈ the 0–8 Hz band) + NZ residual beats keep-32 + NZ residual
  at lower rate. Letting the task-aware layer own more of the spectrum pays off.
- **Practical reading:** a lab can store a standard, decodable DCT layer and add a small NeuroZip
  enhancement layer. Decoders without the model still get the DCT layer (MSE ~0.5).
- **Seed replication** (codec seed 1, DCT16 + residual λ 0.5, 10 subjects, `results/hybrid_s1/`):
  fid 0.124 bpp / MSE 0.407 / NICE 16.2 / clf 11.6; NZ 0.143 / 0.428 / **20.1** / **22.2**; NZ-feat 0.172 /
  0.438 / 20.7 / 24.2. Seed 0 vs seed 1 differ by ≤ 0.2 NICE and ≤ 1.1 clf. NZ − fid NICE per subject:
  +2.2 to +5.3, 10/10.

**Hybrid v2 variants** (`exp_hybrid2.py`, `results/hybrid2/`; DCT16 base, λ 0.5, sub-01/03/06):

| residual layer | bpp | MSE | NICE / lin / clf (fid) | NICE / lin / clf (NZ) | NICE / lin / clf (NZ-feat) |
|---|---|---|---|---|---|
| scalar (reference) | 0.122–0.175 | 0.40–0.43 | 15.3 / 13.5 / 9.9 | 19.3 / 17.5 / 20.4 | 19.5 / 18.1 / 22.1 |
| + base-conditioned post-filter | 0.118–0.163 | 0.38–0.41 | 15.2 / 13.4 / 9.1 | 19.1 / 18.2 / 20.6 | **19.6 / 19.2 / 23.0** |
| RQ 256×4 (fixed 0.139) | 0.139 | 0.40–0.45 | 15.4 / 13.6 / 10.5 | 19.0 / 17.6 / 20.0 | 19.3 / 18.1 / 21.4 |
| RQ 256×2 (fixed 0.106) | 0.106 | 0.42–0.47 | 14.8 / 13.0 / 9.4 | 18.5 / 17.0 / 19.5 | 18.9 / 17.3 / 20.3 |
| h16 (34.7k params) | 0.096–0.136 | 0.45–0.47 | 14.2 / 12.3 / 7.5 | 17.9 / 16.2 / 18.1 | 18.4 / 17.0 / 19.4 |

- A decoder-side post-filter that sees the DCT base and the residual decode is a small free win.
  **Confirmed on 10 subjects:** MSE −0.022 (10/10, p = 0.002), rate −6%, linear probe +1.0 (10/10), NICE
  and clf equal or slightly up. It costs no bits and is worth keeping.
- **Post-filter + RQ 256×4 residual, 10 subjects** (`cond_rq`, fixed 0.138 bpp):

  | objective | MSE | NICE | lin | clf | vs DCT at matched rate (NICE / clf) |
  |---|---|---|---|---|---|
  | fid | 0.391 | 16.3 | 14.2 | 10.8 | |
  | NZ | 0.420 | 20.3 | 19.0 | 23.8 | +3.3 / +12.2 (10/10, 10/10) |
  | NZ-feat | 0.434 | **20.6** | **19.7** | **25.6** | +3.6 / +14.1 (10/10, 10/10) |

  Against the entropy-coded scalar residual, NZ is +0.27 NICE (9/10, p = 0.01) at slightly lower rate. NZ-feat
  is equal on NICE (p = 0.92), +1.0 lin (10/10) and +0.5 clf, at 0.138 vs 0.172 bpp. A fully fixed-length
  enhancement layer is not a compromise.
- **Rate curve of the best configuration** (figure: `figures/hybrid_rd.png`, script `fig_hybrid_rd.py`;
  post-filter + RQ, 1–4 stages of 256 codewords; DCT16 base;
  10 subjects; vs the per-subject DCT envelope at the same bpp):

  | stages | bpp | ratio | MSE fid / NZ-feat | NICE fid / NZ-feat | clf fid / NZ-feat | NZ-feat vs DCT: ΔMSE / ΔNICE / Δclf |
  |---|---|---|---|---|---|---|
  | 1 | 0.089 | 179× | 0.421 / 0.455 | 15.0 / 19.1 | 9.3 / 20.9 | **+0.006** / +4.4 (10/10) / +13.1 (10/10) |
  | 2 | 0.105 | 152× | 0.408 / 0.446 | 15.8 / 20.0 | 10.8 / 24.0 | +0.037 / +4.4 (10/10) / +15.4 (10/10) |
  | 3 | 0.122 | 131× | 0.396 / 0.440 | 15.9 / 20.4 | 10.9 / 25.5 | +0.066 / +4.1 (10/10) / +16.1 (10/10) |
  | 4 | 0.138 | 116× | 0.391 / 0.434 | 16.3 / 20.6 | 10.8 / 25.6 | +0.080 / +3.6 (10/10) / +14.1 (10/10) |

  DCT grid for reference (10-subject means): 0.129 bpp → MSE 0.360 / NICE 16.7 / clf 9.3; 0.260 → 0.294 /
  19.6 / 18.8; 0.521 → 0.231 / 20.0 / 22.4. The fidelity-trained residual tracks DCT (ΔNICE −0.7 to +0.3).
  The NZ residual sits 4 NICE / 13–16 clf points above it at every rate, while costing ≤ 0.08 MSE.
  NZ-feat classifier accuracy above ~0.1 bpp (24–26) exceeds raw single trials (~22). The codec removes
  trial noise the classifier would otherwise see.
- **Coarser base: DCT keep 8 (≈ 0–4 Hz), step 2** (`results/hybrid2_keep8/`, 10 subjects):

  | residual | objective | bpp | ratio | MSE | NICE | lin | clf | vs DCT: ΔMSE / ΔNICE / Δclf |
  |---|---|---|---|---|---|---|---|---|
  | RQ 2 stages | fid | 0.068 | 235× | 0.427 | 15.0 | 13.2 | 9.4 | −0.095 (10/10) / +2.0 / +2.9 |
  | RQ 2 stages | NZ-feat | 0.068 | 235× | 0.470 | **20.1** | 18.9 | **21.8** | **−0.051 (10/10) / +7.1 (10/10) / +15.3 (10/10)** |
  | RQ 4 stages | fid | 0.101 | 159× | 0.409 | 16.1 | 14.0 | 11.4 | −0.012 (7/10) / +0.7 / +3.0 |
  | RQ 4 stages | NZ-feat | 0.101 | 159× | 0.456 | 20.6 | 19.8 | 24.6 | +0.036 / +5.2 (10/10) / +16.2 (10/10) |

  Moving bits from the DCT layer to the task-trained layer pays: at 235× the hybrid is better than DCT on
  fidelity **and** decodability for every subject. The keep-16 base is better only above ~0.12 bpp on MSE.
- **Extreme rates** (`results/hybrid2_keep8/`, `results/hybrid2_keep4/`, 10 subjects, NZ-feat residual, vs DCT at matched rate):

  | base | RQ stages | bpp | ratio | MSE | NICE | lin | clf | ΔMSE / ΔNICE / Δclf vs DCT |
  |---|---|---|---|---|---|---|---|---|
  | keep 4 | 1 | 0.033 | 484× | 0.508 | 17.6 | 16.2 | 15.1 | −0.181 / +9.9 / +11.7 (all 10/10)* |
  | keep 4 | 2 | 0.049 | 325× | 0.491 | **19.3** | 18.5 | **21.1** | **−0.135 / +9.6 / +16.4 (all 10/10)** |
  | keep 8 | 1 | 0.052 | 309× | 0.484 | 18.8 | 17.2 | 17.1 | −0.127 / +8.6 / +12.2 (all 10/10) |
  | keep 8 | 2 | 0.068 | 235× | 0.470 | 20.1 | 18.9 | 21.8 | −0.051 / +7.1 / +15.3 (all 10/10) |

  \* 0.033 bpp is below the DCT grid's lowest rate (0.041), so it is compared with DCT at 25% *more* bits
  (conservative). Fidelity-trained residuals on the same bases: NICE 11.1–15.0, clf 5.1–9.4. The DCT base
  alone helps (MSE −0.1 to −0.2 vs DCT), and the task-trained residual gives the decodability.
  Every NZ-feat point from 484× to 116× is above the learned-only NZ codec and DCT on NICE and clf
  (`figures/hybrid_rd.png`).
- **Seed replication of the best configuration** (`results/hybrid2_s1/`, keep-16 + post-filter + RQ 256×4,
  10 subjects): NZ-feat 0.138 bpp, MSE 0.435, NICE 20.5, clf 25.6 (seed 0: 0.434 / 20.6 / 25.6). Per-subject
  seed differences −0.5 to +0.1 NICE. NZ − fid +2.5 to +6.0 NICE, 10/10, p = 0.002.
- A **fixed-length** RQ enhancement layer matches the entropy-coded scalar residual (NZ: 19.0 vs 19.3
  NICE at the same rate). The whole hybrid then needs only the DCT entropy coder plus fixed-width indices.
- The **35k-parameter** residual codec keeps ~93% of the NZ gain (17.9 vs 19.3 NICE; fid 14.2) at
  ~110×. That is a hybrid small enough for a microcontroller-class encoder.

**Hybrid on CPU** (`exp_edge_hybrid.py`, Apple M4, 1 thread, PyTorch eager, 1 s of 63-ch EEG):
DCT base alone 0.03 ms. Hybrid h128 scalar: encode 0.49 ms / decode 0.50 ms. **Best config (cond + RQ 256×4): encode
0.61 ms / decode 0.61 ms (~1,600× real time)**, 574k encoder params. h16 scalar: 0.19 / 0.16 ms (23k encoder
params); h16 RQ: 0.33 / 0.19 ms (+128 KB fp32 codebooks). The DCT layer is ~5% of encode cost.

**Edge / CPU** (`results/edge_*.json`, 1 thread):

| codec | params | int8 ONNX | encode MACs per 1 s | M4 encode (int8) | x86 encode (fp32) |
|---|---|---|---|---|---|
| h16 | 34.7k | 46 KB | 4.3 M | 0.08 ms | 0.12 ms |
| h64 | 329k | 197 KB | 22 M | 0.22 ms | 0.70 ms |
| h128 (shipped) | 1.17M | 603 KB | 58 M | 0.48 ms | 1.59 ms |

Post-training int8 reproduces 92–96% of integer codes exactly; bit-exact deployment needs
quantization-aware training (next step).

## WS1 cross-subject: the hybrid codec on unseen subjects (`exp_hybrid_xsub.py`, `results/hybrid_xsub/`, 10 folds)

Extreme-rate hybrid (DCT keep 8 base + post-filter + RQ 256×2). Trained on 8,000 random epochs from each of the other
9 subjects. Feature matching goes through each *training* subject's own judge, and nothing from the held-out subject
is used except its channel z-scoring. Scored on the held-out subject's test set with its own evaluators.

| codec (all at ~0.067 bpp, ~240×) | MSE | NICE | lin | clf |
|---|---|---|---|---|
| DCT at the same rate | 0.527 | 12.8 | 11.0 | 6.4 |
| hybrid fid, cross-subject | 0.445 | 14.8 | 12.9 | 7.3 |
| **hybrid NZ-feat, cross-subject** | **0.478** | **17.9** | **16.0** | **16.2** |
| hybrid NZ-feat, within-subject (reference) | 0.470 | 20.1 | 18.9 | 21.8 |

- Cross-subject NZ-feat vs DCT: NICE +5.1, lin +5.0, clf +9.8 (**10/10 each, p = 0.002**), MSE −0.049 (9/10, p = 0.006).
- Cross-subject NZ-feat vs cross-subject fid: NICE +1.2 to +4.4, 10/10 (p = 0.002). The task term transfers.
- Against within-subject training: −2.2 NICE, −5.5 clf. It keeps ~70% of the within-subject NICE gain over DCT. The
  fidelity-trained hybrid transfers essentially losslessly (−0.2 NICE).
- **2× pooled data** (16,000 epochs per training subject; folds run from one cached 10-subject pool,
  `results/hybrid_xsub_per16000/`): NZ-feat MSE 0.470, NICE 18.3, lin 16.7, clf 18.3. Vs DCT: NICE +5.5, clf +12.0,
  MSE −0.058 (**all 10/10, p = 0.002**). Vs the 8k run: NICE +0.42 (9/10 up, p = 0.006), clf +2.1. It keeps 76% (NICE)
  and 78% (clf) of the within-subject gain over DCT, up from 70% / 65%. The gap to per-subject training is
  partly a data-volume gap.
- **Pool-size scaling** (epochs per training subject; `results/hybrid_xsub_per32000/` uses a low-memory loader):

  | per subject | MSE | NICE | lin | clf | share of within-subject gain over DCT kept (NICE / clf) | gap to within-subject (NICE / clf) |
  |---|---|---|---|---|---|---|
  | 8k | 0.478 | 17.9 | 16.0 | 16.2 | 70% / 65% | −2.2 / −5.5 |
  | 16k | 0.470 | 18.3 | 16.7 | 18.3 | 76% / 78% | −1.8 / −3.4 |
  | 32k | 0.469 | 18.4 | 17.0 | 19.3 | 78% / 83% | −1.6 / −2.5 |

  NICE saturates (32k − 16k: +0.1, n.s.). The classifier keeps improving (+0.9, 8/10, p = 0.014). About half the per-subject
  gap closes with pooled volume alone. The rest is subject-specific (cf. adaptation above).
- **Seed replication** (16k pool, codec + pool-sampling seed 1, `results/hybrid_xsub_per16000_s1/`): MSE 0.467, NICE 18.3,
  lin 16.7, clf 19.0 (seed 0: 0.470 / 18.3 / 16.7 / 18.3). Per-subject NICE differences are −0.4 to +0.4. Vs DCT: NICE +5.5,
  lin +5.7, clf +12.6, MSE −0.060 (all 10/10, p = 0.002).
- **Cross-subject on MEG** (4 folds: train on 3 subjects, test on the 4th; 16k epochs each; keep-8 base, 318×;
  `results/hybrid_xsub_per16000_meg/`): NZ-feat MSE 0.461, NICE 13.8, lin 7.9, against DCT 0.659 / 6.7 / 4.6. That is **MSE −0.198,
  NICE +7.1, lin +3.2, all 4/4** (DCT compared at its lowest rate, 0.057 bpp, i.e. with more bits). The within-subject MEG
  codec reaches NICE 15.0. With only 3 training subjects the transfer still keeps ~85% of the within-subject gain.
- **Cross-subject at 325×** (DCT keep 4 base + post-filter + RQ 256×2, 8k pool, `results/hybrid_xsub_keep4/`, 0.049 bpp):
  NZ-feat MSE 0.500, NICE 16.6, lin 15.1, clf 16.2, against DCT at the same rate 0.630 / 9.6 / – / 4.6. That is **MSE −0.130,
  NICE +7.0, clf +11.6, all 10/10 (p = 0.002)**. The within-subject codec reaches 0.491 / 19.3 / 21.1. The fidelity-trained
  cross-subject hybrid also beats DCT on every metric (NICE +3.4, MSE −0.167, 10/10).
- **Few-shot adaptation to the new person** (`exp_hybrid_adapt.py`, `results/hybrid_adapt/`; 16k pool, keep-8 base;
  600 fine-tuning steps on n of the held-out person's ~66k train epochs; 10 folds):

  | codec | MSE | NICE | lin | clf |
  |---|---|---|---|---|
  | pooled, not adapted | 0.470 | 18.3 | 16.6 | 18.8 |
  | + label-free MSE fine-tune, n = 4,000 | 0.441 | 15.7 | 13.9 | 10.3 |
  | + feature-matching fine-tune, n = 1,000 | 0.480 | 18.6 | 17.0 | 19.2 |
  | + feature-matching fine-tune, n = 4,000 | 0.476 | **19.3** | **17.8** | **21.2** |
  | within-subject (all ~66k epochs) | 0.470 | 20.1 | 18.9 | 21.8 |

  - With 4,000 epochs (~6% of one person's data) and a judge, adaptation gives NICE +1.0 and clf +2.3 (10/10, p = 0.002).
    That closes ~55% of the NICE gap and ~80% of the clf gap to per-subject training. 1,000 epochs gives +0.3 NICE (8/10).
  - **Label-free MSE adaptation is harmful:** NICE −2.6, clf −8.6 (0/10 improve), for MSE −0.029. Fine-tuning a
    task-aware codec on fidelity alone erases what the task term learned. Adaptation must keep a task term.
  - **Longer adaptation** (3,000 steps, `results/hybrid_adapt_steps3000/`): n = 16,000 (~24% of one person's data) reaches
    MSE 0.470 / NICE 19.8 / clf 21.9. That is **indistinguishable from per-subject training** on clf (+0.15, p = 0.85) and
    0.27 below it on NICE. n = 4,000 at 3,000 steps gains NICE +1.0 (10/10) but clf only +0.9 (6/10), no better than
    600 steps (it overfits the small set).
  - Caveat: the adaptation judge above is the subject's full-data seed-0 judge (the "lab with a calibrated judge" case).
  - **Strict few-shot (judge trained only on the same n labelled epochs; `results/hybrid_adapt_steps3000_fewjudge/`):
    adaptation hurts.** A 4k-epoch judge is at chance (single-trial img@5 2.8% vs 2.5% chance). Adapting through it costs
    NICE −3.5 and clf −9.1 (0/10 improve). A 16k-epoch judge is still weak (7.6%), and adapting through it is neutral on
    NICE (−0.1) and harmful on clf (−1.6, p = 0.01) and MSE (+0.03, 10/10). Practical rule: **use the pooled codec as-is**
    unless a well-trained judge for the person exists. A judge needs far more labelled data than the codec does
    (cf. the data-scale and fMRI results).
  - **Label-free adaptation through the 9 training subjects' judges** (feature matching on the new person's *unlabelled*
    epochs; `results/hybrid_adapt_steps3000_pooljudge/`): n = 4,000 is slightly harmful (NICE −0.4, 0/10; clf −1.6). n = 16,000
    gives a small, safe gain: MSE −0.010 (10/10, p = 0.002), lin +0.5 (9/10, p = 0.01), NICE +0.2 and clf +0.8 (n.s.).
    Unlabelled recordings can fine-tune the pooled codec a little. Large gains need a person-specific judge.

## WS1 cross-subject (leave-one-subject-out, 4 held-out subjects)

**Judge.** A shared judge body with a per-subject 63×63 input layer, trained on 9 subjects. Zero-shot on
the held-out subject (mean of the 9 layers): 4.6–11.1% single-trial top-5. Fitting **only** the new
subject's 63×63 layer on their calibration (train-split) data raises that to 10.8–15.5% in every fold;
their own fully trained judge gets 17.4–29.7%. Cross-subject decoding is limited by the judge, as Rian's
LOSO found; a 4k-parameter calibration recovers about half the gap.

**Codec.** A NeuroZip codec trained on the other 9 subjects, applied to the held-out person and scored with
*that person's own* independent evaluators, beats an equally pooled fidelity codec on NICE in 8/8
fold×rate cells (+0.7 to +2.6 pts) and on the held-out classifier in 7/8 (+1.2 to +10.2). That is well
below the within-subject gain (own NeuroZip vs own fidelity: +5.3 to +5.9 NICE, +11.0 to +11.6 classifier, 4 folds), so a
**per-person NeuroZip codec is worth training**; the cheap fix to test next is fine-tuning the pooled codec
with the calibrated subject layer. The first fold (sub-02) was the most favourable; the 4-fold mean
replaces it.

| (mean of 4 folds, λ=0.005) | NICE top-5 | classifier top-1 |
|---|---|---|
| pooled fidelity (trained on 9 others) | 14.7 | 11.4 |
| pooled NeuroZip (trained on 9 others) | 16.5 | 16.2 |
| own fidelity | 14.9 | 13.7 |
| own NeuroZip | 20.8 | 24.7 |

## WS4 modality transfer

**THINGS-MEG** (4 subjects, 271 sensors, `RD_SUMMARY_meg.md`): vs fidelity NICE +7.7 to +8.2 pts
(15.9 vs 7.7 at 325×), linear +4.3 to +4.8, 4/4 subjects at every rate. vs DCT: NICE +5.4 at 0.07 bpp
(DCT needs 1.8×), linear +5.9 (3.8×). The attention judge is weak on MEG (13.5% raw single-trial), and
the held-out classifier is unusable (9 training reps per concept), so MEG rests on NICE + linear.

**THINGS-fMRI** (full single-trial release, 3 subjects × 3 seeds, `fmri/FMRI_RESULTS.md`): visual-cortex
voxels (8.8k–12.1k), learned linear transform codec (the conv codec doesn't fit voxel data). NeuroZip
beats fidelity on single trials only above ~800× (+2.5 pts ridge, 27/27) and on the mean of 12 decoded
trials almost everywhere (+4.7 pts). A plain PCA coder matches or beats both learned codecs on single
trials. Concept-level CLIP text targets were used (image features don't cover the fMRI test images).

### Hybrid on THINGS-MEG (`results/hybrid_meg/`, 4 subjects)

DCT keep 16 / step 2 base + NZ residual (λ 0.5): 0.114 bpp, MSE 0.361, NICE 16.6 (NZ-feat 0.117 / 0.378 / 16.9).
Against the MEG DCT envelope at the same rate: **MSE −0.08 (4/4), NICE +1.2 (NZ-feat 4/4)**. Against the
pure MEG NZ codec: MSE −0.11 (4/4), NICE +1.4 (4/4), but linear-probe −2.1. At higher rate (keep-32
base at step 2, 0.21 bpp) the hybrid loses to DCT (NICE −2.5, 0/4). The base was the problem. **With a finer
base (keep 16, step 1.0)** + NZ residual λ 0.5: 0.185 bpp, MSE 0.229, NICE 20.9, lin 13.1 (base alone 0.159 /
0.362 / 18.8). Against the DCT envelope at matched rate: **MSE −0.078 (4/4), NICE +1.7 (3/4; NZ-feat 4/4),
lin +1.4**. On MEG the hybrid beats DCT on both fidelity and decodability at ~0.11 and ~0.19 bpp, but its
task gain over the fidelity-trained residual is uneven across subjects (NICE −0.4 to +3.7). The MEG
effect is real but smaller than on EEG.

MEG hybrid v2 (`results/hybrid2_meg_step1.0/`, keep 16 / step 1.0 base, 4 subjects), vs the DCT envelope at matched rate:

| residual | objective | bpp | MSE | NICE | lin | ΔMSE / ΔNICE / Δlin vs DCT |
|---|---|---|---|---|---|---|
| scalar | fid | 0.179 | 0.202 | 19.4 | 11.8 | −0.112 (4/4) / +0.3 / +0.2 |
| scalar | NZ-feat | 0.188 | 0.240 | 20.8 | 13.0 | −0.063 (4/4) / +1.6 (4/4) / +1.2 (4/4) |
| cond | NZ-feat | 0.186 | 0.256 | 20.4 | 13.6 | −0.049 (4/4) / +1.2 (4/4) / +1.8 (4/4) |
| cond + RQ 256×4 | NZ-feat | 0.174 (fixed) | 0.299 | 20.3 | 13.0 | −0.024 (4/4) / +1.3 (3/4) / +1.4 (4/4) |

On MEG every hybrid beats DCT on MSE and decodability at the same rate. The post-filter, a win on EEG,
does not help here (slightly worse MSE, same NICE). The fixed-length RQ layer costs fidelity but keeps the task gain.

**MEG at extreme rates** (DCT keep 8 base + post-filter + RQ 256×2, 4 subjects; `results/hybrid2_meg_keep8/`,
`results/hybrid2_meg_step1.0_keep8/`):

| base step | objective | bpp | ratio | MSE | NICE | lin | ΔMSE / ΔNICE / Δlin vs DCT |
|---|---|---|---|---|---|---|---|
| 2.0 | fid | 0.050 | 318× | 0.382 | 11.5 | 7.2 | −0.276 / +4.8 / +2.6 (4/4) |
| 2.0 | NZ-feat | 0.050 | 318× | 0.489 | **15.0** | 9.2 | **−0.169 / +8.3 / +4.5 (4/4)** |
| 1.0 | fid | 0.085 | 187× | 0.304 | 16.4 | 9.8 | −0.203 / +4.1 / +2.6 (4/4) |
| 1.0 | NZ-feat | 0.085 | 187× | 0.381 | **18.7** | 11.5 | −0.125 / +6.4 / +4.3 (4/4) |

(MEG DCT grid's lowest rate is 0.057 bpp, so the 318× row is compared with DCT at more bits. Uncompressed
MEG single-trial NICE ≈ 24.4.) As on EEG, the coarse-base hybrid dominates DCT at extreme rates. The task-trained
residual adds +2.3 to +3.5 NICE over the fidelity-trained one. The MEG held-out classifier stays near chance.

## Beyond EEG/MEG: other signals and tasks (`exp_mod.py`, `mods.py`, `results/mod/`)

Same codec family, DCT baseline and hybrid as the EEG work. The judge is swapped for each dataset's own task: a 1-D
CNN classifier (or, for ECoG, a contrastive word-embedding model) trained on raw training windows and frozen.
Scoring uses two evaluators that never enter any codec loss, both trained on raw training data: **cnn2**, a different
CNN (other kernels, width and seed), and **lin**, a linear model on per-channel log power spectra (shift-invariant).
A linear model on the raw time series is at chance for ECG, where beats are not time-locked. Splits never share a
patient, subject or story section. Single seed per dataset.

| dataset | signal | windows (train / test) | task, metric | uncompressed cnn2 / lin |
|---|---|---|---|---|
| PTB-XL 1.0.3 | 12-lead ECG, 10 s @ 100 Hz | 19,230 / 2,158 (patient-disjoint fold 10) | 5 diagnostic superclasses, macro AUROC | 0.908 / 0.847 |
| Podcast ECoG (OpenNeuro ds005574) | high-gamma, 72–235 electrodes, 2 s word windows @ 64 Hz | ~4,100 / ~1,030 per patient (last 20% of story) | word → GPT-2-XL layer-24 embedding (PCA-50), percentile rank (chance 0.5) | 0.576 / 0.53 (9-patient mean) |
| Sleep-EDF Expanded (cassette) | Fpz-Cz + Pz-Oz EEG + EOG, 30 s @ 100 Hz | 153,080 / 42,389 (119 / 34 recordings, subject-disjoint) | 5-stage sleep scoring, balanced accuracy (chance 0.2) | 0.747 / 0.706 |
| GRABMyo 1.1.0 | 28-ch forearm + wrist EMG, 0.5 s @ 1024 Hz | 71,638 / 35,819 (days 1–2 → day 3) | 17 gestures on a new day, balanced accuracy (chance 0.06) | 0.908 / 0.804 |

**ECG (PTB-XL): learned compression wins, the task term barely matters.** A fidelity-only learned codec keeps
AUROC 0.888 at 0.118 bpp (135×). DCT needs 0.43 bpp to reach 0.743. NeuroZip feature matching gives 0.900
(0.161 bpp). The hybrid with a NeuroZip residual reaches 0.906 / lin 0.856 at 0.192 bpp (83×), against 0.899 / 0.853
for the same hybrid with a fidelity residual. Diagnosis dominates the ECG waveform, so a good fidelity codec already
keeps it. **Boundary:** task-aware compression pays when the task signal is a small part of the recording, not when
it is the recording.

**Intracranial ECoG, 9 patients: the EEG result transfers.** Mean cnn2 percentile rank (uncompressed 0.576) and the
share of above-chance decodability kept:

| codec | bpp | cnn2 | kept |
|---|---|---|---|
| fidelity only (λ 0.5) | ~0.02 | 0.508 | 10% |
| hybrid (DCT keep 4 + RQ 2 stages), fidelity residual | ~0.05 | 0.526 | 34% |
| NeuroZip feature matching (λ 0.5) | ~0.05 | 0.546 | 60% |
| **hybrid, NeuroZip residual** | **~0.05 (~320×)** | **0.557** | **75%** |

NZ-feat − fid +0.038 (9/9, p = 0.004). Hybrid NZ − hybrid fid +0.031 (8/9, p = 0.008). Hybrid NZ vs the DCT envelope
at the same rate +0.031 (9/9, p = 0.004). The label-free feature-matching term beats the labelled embedding loss
(0.546 vs 0.531). As on EEG, the training judge scores above uncompressed (judge gaming), so only cnn2 counts. Two
patients with almost no word signal (sub-02, sub-05: raw ≤ 0.53) contribute little either way. The linear evaluator
barely decodes words even uncompressed, so it cannot separate codecs here.

**Sleep staging (Sleep-EDF): large gain, label-free works.** Balanced accuracy (cnn2 / lin):

| codec | bpp | ratio | MSE | cnn2 | lin |
|---|---|---|---|---|---|
| uncompressed | 16 | 1× | 0 | 0.747 | 0.706 |
| DCT, best grid point ≤ 0.5 bpp | 0.477 | 34× | 0.129 | 0.630 | 0.408 |
| fidelity λ 0.5 | 0.194 | 83× | 0.152 | 0.577 | 0.411 |
| fidelity λ 0.05 | 0.692 | 23× | 0.088 | 0.674 | 0.558 |
| NZ task loss λ 0.5 (needs stage labels) | 0.278 | 58× | 0.152 | 0.728 | 0.695 |
| **NZ feature matching λ 0.5 (label-free)** | **0.259** | **62×** | 0.168 | **0.729** | 0.641 |

NeuroZip at 0.26 bpp is within 0.02 of uncompressed staging and beats a fidelity codec spending 2.7× the bits. DCT's
low-pass cut removes spindles and alpha, which define the stages, so its staging collapses (≤ 0.63 at any rate tested).
The hybrid works (keep-94 base + RQ 2: NZ 0.734 vs fid 0.644 at 0.694 bpp; keep-188: 0.734 vs 0.638 at 0.724 bpp) but is
not rate-efficient for 30 s windows:
fixed 8-bit codes per latent step cost ~0.69 bpp. The plain NZ codec is the better operating point here.

**Gesture EMG on a new day (GRABMyo): large gain, a boundary for the hybrid.** Balanced accuracy (cnn2 / lin):

| codec | bpp | ratio | MSE | judge | cnn2 | lin |
|---|---|---|---|---|---|---|
| uncompressed | 16 | 1× | 0 | 0.917 | 0.908 | 0.804 |
| fidelity λ 0.5 | 0.135 | 119× | 0.167 | 0.573 | 0.552 | 0.458 |
| fidelity λ 0.05 | 0.320 | 50× | 0.114 | 0.691 | 0.662 | 0.547 |
| **NZ feature matching λ 0.5** | **0.160** | **100×** | 0.189 | 0.884 | **0.740** | **0.617** |
| NZ feature matching λ 0.05 | 0.345 | 46× | 0.143 | 0.894 | 0.795 | 0.635 |
| hybrid keep-16 + RQ 2, NZ residual | 0.100 | 161× | 0.341 | 0.862 | 0.554 | 0.465 |

NZ at 0.160 bpp beats the fidelity codec at 2× the bits (0.740 vs 0.662). At 0.345 bpp it keeps 88% of uncompressed
accuracy. Two caveats:
- **The DCT baseline is unfair for EMG.** It keeps the lowest coefficients (≤ 128 Hz here), but EMG power is at
  20–450 Hz, so DCT scores 0.06–0.45. The energy-ordered transform codec below fixes the band issue and does no better
  (0.30 at NZ's rate).
- **The DCT-base hybrid fails on EMG, with judge gaming.** Its low-pass base discards the signal, and the NZ residual then
  satisfies the judge (0.86) far more than the independent CNN (0.55). The hybrid suits signals whose task information
  is low-frequency (EEG, MEG, ECoG high-gamma envelope). The plain NZ codec is the choice for broadband signals.

**Fair classical baseline** (`dcte` in `results/mod/`): an energy-ordered transform codec keeps, per channel, the k DCT
coefficients with the highest train variance (not just the lowest frequencies), with the same quantization and
entropy-coded rate. It answers the objection that low-pass DCT is unfair for broadband signals. It changes nothing.
At the NZ codec's own rate, energy-ordered DCT reaches ECG AUROC 0.660 (NZ 0.900), EMG 0.303 (NZ 0.740; low-pass 0.337) and
ECoG hybrid − energy DCT +0.029 (9/9, p = 0.004; low-pass: +0.031), sleep staging 0.635 at NZ's rate (NZ 0.729; energy DCT's best anywhere in its grid is 0.663, at 0.444 bpp). Neither classical codec reaches NZ's ECG or EMG accuracy
anywhere in its grid (up to ~0.5 bpp). On ECoG, energy DCT needs 4–9× the hybrid's bits on the 5 patients where it gets
there at all. (Evaluators were retrained for this pass with the same seeds.)

**Across modalities.** The task term matters in proportion to how small a part of the recording the task information is.
It is large for EEG/MEG single trials, ECoG word identity, sleep stage and gesture. It is negligible for ECG diagnosis,
where a fidelity codec already keeps it. Label-free feature matching matched or beat the labelled task loss on 4/4 new
datasets (ECoG 0.546 vs 0.531, sleep 0.729 vs 0.728, EMG 0.740 vs 0.736, ECG 0.900 vs 0.895).

## Negative results / things that did not work

- The conv-autoencoder family is a **poor fidelity codec** for EEG: single-trial MSE ~0.7 where DCT gets
  0.28 at the same rate, and more latent channels or epochs don't fix it (`diag/fid_capacity.py`). This is
  why DCT is now a required baseline. Largely resolved by the DCT-base + NZ-residual hybrid (item 9):
  MSE 0.43 at 0.14 bpp with better task scores than the pure codec.
- Category-classifier judge: undecodable from single trials, so it gives no signal (original) or harmful signal (fixed head).
- fMRI: no single-trial advantage at moderate rates; PCA is strong.
- MEG held-out classifier: chance (too few repetitions).
- **A CLIP-free, repetition-contrastive judge does not train** (`exp_ssl.py`). InfoNCE between two single
  trials of the same image, or a trial vs the mean of its other 3 repetitions (temperatures 0.07–0.2,
  batches 64–256), stays exactly at ln(batch) and gives chance test identification (0.5% vs CLIP judge
  97.5% split-half). Same-image single trials are barely more similar than different-image ones (cosine 0.033
  vs 0.019, sub-01). With 4 repetitions per image there is not enough signal to bootstrap a judge. CLIP's
  semantic structure is what makes the judge learnable.
- **Noise2Noise compression collapses** (`exp_n2n.py`, 3 subjects). Training the codec to reconstruct a
  different repetition (or the mean of the others) makes it output a near-stimulus-independent evoked
  waveform: 0.013 bpp, NICE 5.4 (fidelity codec 11.7). It looks excellent on MSE to the ERP (0.019) and is
  useless for decoding. Added to CLIP feature matching it saves 17% rate (0.083 vs 0.100 bpp), but loses
  0.5 NICE and 4.2 classifier points. Given the flat NZ rate curve, that is a different operating point, not a gain.
- **An untrained judge does nothing** (`feat_rand`, 3 subjects): feature matching through a frozen random
  network = fidelity (NICE 11.8 vs 11.7, clf 6.7 vs 6.3). The benefit comes from what the judge has
  learned, not from a perceptual-loss-style architectural prior.

## Suggested edits to the proposal / paper text

- Replace "localized to occipitotemporal electrodes and the N170 window (p < 0.001, 10,000 permutations)"
  with: "on single trials across 10 subjects the preserved signal is concentrated in occipito-parietal
  channels (10/10 subjects, permutation p < 0.001 each) and in the early evoked response (~80–300 ms)."
- Report rates on the stored unit (single trials), and add DCT as a baseline in every rate-retrieval figure.
- State the scope: largest gains for single trials at 100–300×; on heavily averaged data a classical
  codec is competitive above ~0.1 bpp.

## Open items

- Done: seeds 0–1 on all 10 subjects (seed 2 on 5), architecture on 3 subjects, LOSO on 4 folds
  (sub-02/05/08/10). Remaining LOSO folds are optional.
- Done (2026-12-01): VQ vs RQ on 10 subjects; DCT-base + NZ-residual hybrid on 10 subjects.
- Done: hybrid seed replication (10 subjects), hybrid v2 variants (conditioned post-filter, RQ, h16),
  hybrid on MEG, CLIP-free judge / Noise2Noise / random-judge controls (negative).
- Done: conditioned post-filter + RQ residual on all 10 subjects; MEG with a finer base.
- Done: extreme-rate hybrid (keep 4/8 bases), seeds, MEG transfer, 10-fold cross-subject hybrid.
- Done: cross-subject with 2× pooled data; cross-subject at 325×.
- Done: few-shot adaptation (label-free hurts; 4k epochs + judge closes most of the gap).
- Done: longer adaptation (16k epochs ≈ per-subject quality).
- Done: strict few-shot adaptation (negative: a weak judge degrades the codec).
- Done: label-free adaptation via the pooled judges (small gain at 16k unlabelled epochs).
- Done: pool-size scaling 8k / 16k / 32k.
- Done: cross-subject seed replication; cross-subject on MEG.
- Next: quantization-aware int8 for the residual codec; few-shot adaptation of the pooled codec to a new subject.
- **NSD needs the data-access agreement signed by you/Rian** (not done on your behalf).
- iEEG stretch, UCSF lab outreach (WS5), quantization-aware int8, entropy-coded RVQ indices
  (worth ≤ 8%).
- archy disk: `data_fmri_full/` is 86 GB; its `parts/` download chunks (43 GB) can be deleted.
