# NeuroZip: Task-Aware Neural Compression of Brain Recordings for Searchable Neuroimaging Archives

**Project co-leads:** Rian Butala (rianbutala@gmail.com) and Avinash Senthil (reachavinashs1@gmail.com)
**Origin:** QBI Hackathon 2026 (UCSF), 3rd place, Team NeuroZip | **Duration:** 9 months | **Requested:** $8,600

## Justification: why do this

Neuroimaging datasets that pair brain recordings with sensory stimuli now reach millions of trials and are the substrate for decoding and brain-computer-interface research. Storing them is expensive: one million EEG epochs is roughly 30 GB at float16, and THINGS-EEG was re-released in reduced precision purely to halve its footprint. The standard remedy, lossy compression that minimizes waveform reconstruction error, is silently harmful: it preserves the loud, high-variance parts of the signal while discarding the low-dimensional decodable content that is the reason the data were recorded. No existing codec has an objective that knows what a brain recording is for, so large archives are neither cheap to store nor searchable by content.

## What we will do

NeuroZip trains a codec against a frozen brain-to-CLIP projector that scores whether stimulus identity survived compression, so gradient flows through the frozen judge into the decoder. The same judge encodes free-text queries at inference, making the compressed corpus searchable in natural language. Five workstreams:

1. **Generalization.** Move from one subject to all ten THINGS-EEG subjects. Add leave-one-subject-out cross-subject training and single-trial (non-averaged) evaluation to show the per-bit retrieval advantage is not an artifact of 80-repetition averaging. Report per-subject variance, not just pooled means.

2. **Statistical rigor.** Formalize matched-bitrate rate-distortion comparison against fidelity-only baselines and published EEG decoders (NICE, Wu et al. 2025). Extend the independent-classifier control and the 10,000-permutation spatial test to every tier and subject, with multiple seeds and confidence intervals.

3. **Architecture and scaling.** The frozen-judge design is modality-agnostic and portable: the codec never touches CLIP, only a small projector trained once per modality. We will test:
   - (a) a learned entropy model with hyperprior conditioning to replace the factorized Laplace prior;
   - (b) multi-judge training, summing task terms from several frozen projectors (image-CLIP, text-CLIP, category classifier) so several kinds of meaning survive at once;
   - (c) a streaming/causal variant for continuous recordings, which is what wearable EEG produces;
   - (d) progressive tiers, one bitstream decodable at several quality levels.

   Crucially we will characterize the method across the full deployment range: from edge and CPU inference up to large-scale models on very large corpora. The edge case points at real-world use beyond research archives: continuous wearable biosignals (EEG, heart rate) today must be offloaded to a paired phone because the raw stream is too large to keep on-device, but a lightweight task-aware codec compressing at the source could keep far more on-device and transmit far less while preserving the parts that carry meaning. Showing the objective holds from a wearable to a big decoder over multi-million-trial archives is what turns a hackathon result into a method others adopt.

4. **Modality transfer.** Apply the identical objective where the answer is not known in advance, in priority order:
   - **NSD** (Natural Scenes Dataset, 7T fMRI): strongest first choice because it is large, public, and has precomputed CLIP-aligned features so only the projector changes;
   - **THINGS-MEG**: shares our exact stimulus set and isolates modality while holding semantics fixed;
   - **Public iEEG corpora**: high signal-to-noise ratio tests whether gains come from denoising or genuine task-awareness.

   We will complete NSD and THINGS-MEG and treat iEEG as a stretch goal.

5. **Integration with active UCSF labs.** We want to embed our compression layer directly into experiments that groups at UCSF are already running, rather than only testing on public archives. By adding NeuroZip as a drop-in layer in a live decoding, BCI, or stimulus-response study, we learn the real use cases, failure modes, and storage and latency constraints that a public dataset never surfaces, and the host lab gets a smaller, searchable version of their own data in return.

## Connection to the hackathon project

This directly continues the 3rd-place hackathon project by the same two people. On one subject, at 144x compression, the task-aware codec improved top-5 retrieval by 4 to 11 points over a fidelity baseline of matched architecture and budget, at under 5% cost in reconstruction MSE, and the preserved signal localized to occipitotemporal electrodes and the N170 window (p < 0.001, 10,000 permutations). The grant converts that prototype into a multi-subject, multi-modality, statistically controlled study spanning the full edge-to-large-scale range.

## Mentorship and connections we are seeking

This is the part of the grant we most want to maximize. We have published a few papers before, but they were all analyses of existing architectures; turning this into a peer-reviewed publication is different, because it requires usability feedback from the professors and researchers who would actually use the codec, and that communication is exactly what the QBI mini-grant is set up to provide. We are asking for:

- a faculty mentor for regular guidance on framing, experimental design, and venue choice (ideally 1 to 2 hours per month);
- a senior researcher or postdoc for closer review of the compression and statistics and hands-on help with figures and manuscript writing, which the program explicitly offers;
- introductions to one or two UCSF labs running live neural-recording experiments, to provide a concrete setting for workstream 5.

## Timeline (9 months)

| Months | Work |
|---|---|
| 1–2 | All 10 THINGS-EEG subjects, cross-subject and single-trial harness, secure mentor, begin lab outreach. |
| 2–4 | Matched-bitrate benchmarking and controls, entropy-model and multi-judge extensions. |
| 4–6 | NSD and THINGS-MEG transfer, large-scale scaling runs, partner-lab integration, figures, pre-print at month 6. |
| 7–9 | Venue submission, iEEG stretch goal, open codec and demo release. |

---

## Progress log

### 2026-10-15 — Workstream 1 kickoff (all 10 subjects, single-trial, LOSO)

Full tables: [tests/results/SUBJECTS.md](tests/results/SUBJECTS.md). Harnesses: `tests/exp_subjects.py` (`--holdout` for the classifier check), `tests/exp_loso.py`, `tests/exp_shipped_single.py`; summary: `tests/summarize_subjects.py`.

**Setup.** All 10 THINGS-EEG subjects downloaded. Fixed a loader bug: normalization stats were cached in one shared file, so every subject would have been z-scored with sub-01's stats; now cached per subject (sub-01 keeps the legacy path the shipped checkpoints use). Added `single_trial()` and `k_averaged(k)` test views next to `trial_averaged()`.

**Protocol.** Per subject: train that subject's frozen judge (12 epochs, fixed in advance for all subjects), then per rate tier train a fidelity codec and branch it into fidelity-continued vs. NeuroZip (task loss), same architecture, init and step count. Score on avg80 (paper protocol), avg4, and single trials (16,000 queries). Matched-bitrate comparisons interpolate each subject's fidelity rate curve at NeuroZip's actual bpp. Stats are paired across subjects (t-test and Wilcoxon).

**Results.**
- *Within-subject, 10 subjects, 3 seeds:* single-trial image top-5 at matched bitrate, NeuroZip beats fidelity by +6.8 to +7.0 pts (seed 0: 18.4% vs. 11.3%), +7.6 to +7.8 (seed 1), and +6.5 to +7.6 (seed 2). That holds on **10/10 subjects in every tier and every seed** (paired p between 1e-8 and 4e-5). On the 80-rep averages the gain is smaller and noisier (+2 to +5 pts, 7–9/10 subjects). The advantage is *larger* without averaging, so it is not an artifact of the 80-repetition protocol.
- *Non-circular check, all 10 subjects (seed 2):* a per-subject concept classifier, trained on raw EEG from 60 test reps and never exposed to the codec, scores reconstructions on the 20 reps it never saw. Single-trial top-1: NeuroZip 14.7–15.5% vs. fidelity 8.2–9.0% (raw 19.6%, chance 0.5%; 10/10 subjects, p ≈ 1e-7). 20-rep averages: 61.5–62.2% vs. 42.7–45.8% (raw 95.8%). The task-aware gain is not just the codec gaming its own judge.
- *Cost:* NeuroZip's single-trial reconstruction MSE is ~4–7% higher than fidelity's (e.g., 0.74 vs. 0.71); on 80-rep averages its MSE is lower (0.038 vs. 0.049).
- *Shipped v4 checkpoints, sub-01, single trials:* NeuroZip 14.6–15.0% vs. fidelity 8.2–9.9% image top-5 (judge). The independent held-out classifier agrees when scored on the 20 test reps it never trained on: single-trial top-1 9.2–9.9% vs. 4.6–6.2% (raw 8.5%, chance 0.5%); 20-rep averages 82–88% vs. 47–72%. NeuroZip's lowest-rate tier (0.11 bpp) beats fidelity's highest (0.25 bpp).
- *Found and fixed a leak in the classifier control:* the shipped held-out classifier trains on 60 of the 80 test reps per concept, so scoring it on all 80 reps (as a naive single-trial eval would) puts 75% of the scored trials in its training set. `exp_shipped_single.py` scores it only on the 20 unseen reps. `evaluate.py` scores the classifier on the 80-rep average, so it has the same leak for the headline holdout number; worth re-checking.
- *Leave-one-subject-out:* a judge trained on 9 subjects reaches only 12.9% avg80 / 7.9% single-trial top-5 on the held-out subject (vs. 39% / 20% within-subject). NeuroZip still wins on single trials for 10/10 held-out subjects, but by only +0.8 pts; no difference on averaged views. Cross-subject transfer is limited by the judge, not the codec.

**Caveats.**
- Judge-based retrieval is circular (same judge as training). The classifier check above addresses this, but the classifier is trained on test-split reps of the same 200 concepts. It is independent of the codec, not of the concepts.
- Judges are short-trained (12 epochs) and vary a lot by seed (sub-01 avg80 top-5: 24.5% seed 0 vs. 39.5% seed 1). The epoch count was chosen from sub-01's test curve, then frozen for all subjects.
- Rates come from the modeled factorized prior (≈0.12–0.25 bpp, ~65–130×), not a range-coded bitstream.

**Next.**
1. Re-check `evaluate.py`'s headline holdout number, which scores the classifier on 80-rep averages that include its 60 training reps.
2. Cross-subject judge: subject embeddings or per-subject adapter layers, since LOSO is judge-bound.
3. The 10,000-permutation spatial test per subject; comparison against published decoders (NICE, Wu et al. 2025) (WS2).
4. Mentor and lab outreach (months 1–2, non-code).

### 2026-11-14 — Repeated-stimulus-confound control (independent, stimulus-disjoint judges)

Full table: [tests/results/INDEP_JUDGE.md](tests/results/INDEP_JUDGE.md). Harness: `tests/exp_indep_judge.py`; summary: `tests/summarize_indep.py`.

**Why.** Kilgallen, Pearlmutter & Siskind (arXiv 2508.00531) show EEG decoding is inflated by 4–7 pts when a model is scored on new repetitions of stimuli it was trained on. Our held-out classifier control (above) is exactly that protocol: trained on 60 reps of the 200 test images, scored on the other 20. Its absolute numbers (NZ 15% vs fidelity 9%, raw 19.6%) are therefore confounded. The judge-based retrieval is stimulus-disjoint but circular.

**Protocol.** Same codec protocol as WS1 (10 subjects, seed 0, 3 tiers, fidelity curve interpolated at NeuroZip's bpp). Every codec is additionally scored by two judges that never see a codec and never see a test image, so they are neither circular nor stimulus-confounded: **B**, a conv-only projector (no attention, different seed) trained with InfoNCE on the train split; **C**, a closed-form linear ridge EEG→CLIP map whose λ is chosen on an image-grouped 10% slice of train (never on test). p is an exact paired sign-flip test (floor 0.002 with 10 subjects).

**Results (single-trial image top-5, matched bitrate, 0.14–0.25 bpp ≈ 64–115×).**
- Circular judge A: NZ 18.8% vs fidelity 11.5% (+7.2 pts, 1.63×), 10/10 subjects.
- Independent conv judge B: 14.2% vs 10.2% (+4.1 pts, 1.40×), 10/10 subjects, every tier, p = 0.002.
- Independent ridge judge C: 14.0% vs 10.7% (+3.3 pts, 1.31×), 10/10 subjects, every tier, p = 0.002.
- Retention of raw single-trial decodability: B 73% (NZ) vs 53% (fidelity); C 86% vs 66%.
- Top-1 follows suit (B 3.9% vs 2.6%; C 3.9% vs 2.8%; 10/10, p = 0.002).
- 80-rep averages: smaller, noisier gains (B +2.1 pts, 7–9/10, p ≈ 0.01–0.03; C +1.6–2.4 pts, n.s.).

**Read.** The task-aware gain survives with judges that are neither circular nor stimulus-confounded, on every subject. About half of the circular gain (+7.2 → +3.3–4.1) is specific to the judge the codec trained through. The other half transfers to unseen decoders, including a linear model from a different family. These independent-judge numbers replace the held-out classifier as the headline non-circular result.

### 2026-11-14 — "Just store the embedding" baseline + held-out tasks

Full table: [tests/results/EMBED_BASELINE.md](tests/results/EMBED_BASELINE.md). Harness: `tests/exp_embed_baseline.py`; summary: `tests/summarize_embed.py`.

**Question.** If the codec only keeps what judge A needs, why not store A's 512-d embedding? And does each stored format still serve tasks it was not trained for?

**Protocol.** 10 subjects, seed 0, same codec protocol as WS1. Stored formats: judge-A embedding of each raw epoch at fp16 / int8 / binary (0.52 / 0.26 / 0.032 bpp), fidelity and NeuroZip codecs at 3 tiers. Target task = 200-way single-trial image retrieval through judge A (maximally favorable to the embedding). Held-out tasks, ground truth from the raw single trial: recording-session ID (4-way, from the per-trial `session` field), occipital alpha log power, frontal theta log power, occipito-temporal evoked amplitude (window chosen on the train-split grand average). Every format gets a decoder trained on its own stored train-split data (logistic for session, ridge for embeddings; codecs use the feature formula on the reconstruction).

**Results (low tier, mean of 10).**
- Target: binary embedding 17.8% top-5 at 0.032 bpp (492×) vs NeuroZip 18.6% at 0.139 bpp (115×); NZ +0.8 pts, 9/10, at ~4× the bits. fp16 embedding 20.6% (= raw) beats NZ. Fidelity 11.7%.
- Held-out: NZ vs binary embedding wins 10/10 on every task (session 53.9% vs 29.8%, alpha r 0.60 vs 0.12, theta 0.34 vs 0.04, evoked 0.83 vs 0.10; p = 0.002).
- NZ vs fidelity: ties on session, alpha and evoked; loses frontal theta (r 0.34 vs 0.41, 0/10, p = 0.002). Consistent with bits moving to visual cortex.
- Raw-trained session decoder applied to reconstructions falls to chance for both codecs (distribution shift), so own-format decoders are the fair measure; raw EEG itself is 97.9%.

**Read.** "Smaller than an embedding" is false on the target task. A hybrid of binary embedding plus fidelity codec (~0.151 bpp) roughly matches NZ through judge A, but its task information is readable only by judge A. Unseen decoders (B, C in the confound control) see only the fidelity half (10.2–10.7% vs 14.0–14.4% on NZ). NeuroZip's defensible property is that task information lives in the signal itself and survives a change of downstream model.

### 2026-11-25 — Related work noted: tufazip (Tufa Labs)

[github.com/Tufalabs/tufazip](https://github.com/Tufalabs/tufazip) (MIT; blog: https://tufalabs.ai/research/tufazip). A lossless neural compressor for the Large Text Compression Benchmark. enwik9 (1 GB of Wikipedia) compresses to 100,958,324 bytes, for a ranked total of 105,388,353 bytes including the decoder. An online Transformer, initialized from a quantized offline prior, predicts the next token and an arithmetic coder turns those predictions into bits. Decoding takes ~645,748 s on 2× B200. v2 released 2026-09-30.

**Relevance.** It sits at the opposite end from NeuroZip (lossless and generic vs. lossy and task-aware), so it is not a competitor. Useful as a reference arithmetic coder for reporting range-coded bits, as evidence for online adaptation of the entropy model (a possible route to the cross-subject gap), and as a related-work citation for "compression = prediction" and its decode-time cost.

### 2026-12-15 — Leak fix, real file sizes, a timing correction, GPU runs on RunPod

**`evaluate.py` holdout leak fixed** (commit 2fee379). The held-out classifier is now scored only on the 20 test reps it never trained on: 20-rep average (`holdout_top1`) and single trials (`holdout_top1_single`). Shipped v4 low tier, sub-01: raw 96.0% / 8.5%, fidelity 46.5% / 4.6%, NeuroZip 84.0% / 9.2%. The old 88–100% numbers in `scores.json` are inflated. They are still quoted in README.md, results.md, README.research.md, ARCHITECTURE.md, presentation_prompt.md, pitch.md, pitch-extended.md and pitch.html; not yet edited.

**Real file sizes** ([tests/results/REAL_BITS.md](tests/results/REAL_BITS.md), `tests/exp_real_bits.py`). Every shipped v4 codec's latents were range-coded, decoded and checked identical (all round trips ok).
- Coded size matches the modeled size to within 0.01%, so earlier modeled rates stand.
- The 144× headline is real for 80-rep averages (NeuroZip low 0.111 bpp). Single trials cost more bits: NeuroZip low is 0.139 bpp = 115× on single trials.
- One file per trial adds ~1 byte per file (~275 B per NeuroZip-low trial).
- Counting the decoder (2.37 MB fp32): it doubles the size of a 10,000-trial archive, adds ~9% at 100,000 trials, and under 1% from 1,000,000 trials. Search also needs the judge (12.1 MB at fp16).

**Timing correction.** The data files store `times` = -200..996 ms (300 points), but `eeg` holds 250 samples. Decoding picture identity in sliding 100 ms windows (sub-01) gives above-chance accuracy from the first window, peaking around 110–200 ms. So the 250 samples are **0–996 ms after picture onset**, 4 ms each. The hackathon scripts (`scripts/phase1_bio_figures.py`) used `np.linspace(-200, 996, 250)`; their "N170 window, 150–200 ms" was really ~290–330 ms. `tests/exp_spatial.py` re-tests space and both time windows per subject on the corrected axis.

**Confidence intervals.** `tests/summarize_indep.py` now adds a bootstrap 95% CI of the mean NeuroZip − fidelity gain over subjects. Single-trial top-5, low tier: conv judge +4.1 pts [+3.4, +4.8], ridge judge +3.3 pts [+2.8, +3.8].

**Compute.** The local GPU is shared and was fully used by another project, so multi-judge training (`tests/exp_multi_judge.py`), outside-judge seeds 1–2 and the space/time test run on a QBI RunPod pod (1× RTX PRO 6000, 96 GB; 31 GB RAM cap, so two jobs at a time).

**Results from the pod runs (same day).**
- *Multi-judge training* ([tests/results/MULTI_JUDGE.md](tests/results/MULTI_JUDGE.md), 10 subjects, seed 0, single-trial image top-5, gain over fidelity at the arm's own bitrate). Training through three judges (attn A, attn A2, conv B2) instead of one (A):
  - held-out conv judge B: gain rises from +3.8–3.9 to +5.6–6.1 pts (multi − single = +1.8 to +2.2 pts [95% CI about +1.1 to +2.8], 10/10 subjects, p = 0.002, every tier);
  - held-out ridge judge C (a model family not in the training set): only +0.3–0.4 pts more (6–7/10 subjects, p = 0.04–0.09);
  - its own judge A: unchanged (+0.2 pts); bitrate barely moves (+0.001–0.003 bpp).
  - Read: training through several judges moves the gain onto unseen judges *of a family it trained through*, but barely onto a new family. The next test is to put a linear judge in the training set and hold out a different family.
- *Outside judges, 3 seeds* ([tests/results/INDEP_JUDGE.md](tests/results/INDEP_JUDGE.md)). Single-trial gain, seed-averaged: conv B +4.5 pts [+3.8, +5.3], ridge C +3.4–3.5 pts [+3.0, +4.0], 10/10 subjects every tier; per-seed means range +4.1 to +4.8 (B) and +3.2 to +3.9 (C). The result does not depend on the seed.
- *Space and time* ([tests/results/SPATIAL.md](tests/results/SPATIAL.md), 10 subjects, low tier, single trials, reconstruction error only, so no judge involved). NeuroZip keeps the 13 occipito-temporal channels better than the rest in 10/10 subjects, significant (p < 0.05, 10,000 random channel sets) in 8. Time: no subject is individually significant for the true N170 window (148–200 ms) or the hackathon's mislabeled window (292–332 ms). Across subjects, though, the true N170 window is favored in 9/10 (sign test p = 0.021; mean ~1.5% lower relative MSE); the hackathon window in 8/10 (p = 0.11). Folding the epoch onto the 200 ms picture cycle, the same 148–200 ms phase after the *other* pictures is not favored (0/10), so the tilt is specific to the viewed picture's N170. On 80-rep averages there is no effect (4/10). Claim: visual-channel preference (strong); a small, consistent tilt toward the viewed picture's N170 (weak, group-level only). Retire the hackathon N170 number (wrong window).

### 2026-12-16 — N170: measured as picture information, NeuroZip keeps it

Full table: [tests/results/TIME_INFO.md](tests/results/TIME_INFO.md). Harness: `tests/exp_time_info.py`.

**Why the waveform-error test understated it.** On single trials in the 148–200 ms window (sub-01), 94.7% of signal power is trial noise, 4.4% is picture-specific, and 0.8% is the response every picture shares. A real difference in picture information therefore appears as only a ~1.5% difference in waveform error.

**Protocol.** 10 subjects, low tier, exp_subjects.py codec protocol. For each 52 ms window, a ridge decoder (EEG→CLIP, one value per channel) is fit on raw train EEG only. It never sees a codec or a test image. It then scores image top-5 on all 16,000 single test trials of raw, fidelity and NeuroZip EEG. Kept = (codec − chance) / (raw − chance).

**Result (single trials).**

| window | fidelity kept | NeuroZip kept | NeuroZip wins |
|---|---|---|---|
| 104–156 ms (N170) | 74% | 98% | 10/10 (p = 0.002) |
| 156–208 ms (N170) | 66% | 94% | 9/10 (p = 0.021) |
| 208–416 ms (four windows) | 64–78% | 95–102% | 10/10 each |

Before 100 ms and after ~470 ms there is little picture information in raw EEG, and the codecs do not differ. On 80-rep averages (200 queries only) results are noisy; in the early N170 window NeuroZip keeps 83% vs 45% (9/10).

**Claim (replaces the 2026-12-15 wording).** NeuroZip keeps nearly all (94–98%) of the picture information in the N170 window, where fidelity keeps 66–74%, in 9–10 of 10 subjects. This is part of keeping the whole 100–420 ms visual response, not an N170-specific preference. The hackathon N170 number stays retired: it was measured at ~290–330 ms.
