"""Grant workstream 2: where in space and time NeuroZip keeps the signal, per subject.

Timing. Each data file stores `times` = -200..996 ms (300 points) but `eeg`
holds 250 samples. Per-window decoding (see GRANT_PLAN.md, 2026-12-15) shows
picture identity is decodable from the first 100 ms of the array and peaks at
~110-200 ms, so the 250 samples are 0..996 ms after picture onset (4 ms each).
The hackathon scripts (scripts/phase1_bio_figures.py) used
np.linspace(-200, 996, 250), which stretches the axis: their "N170 150-200 ms"
window is really ~290-330 ms. Both windows are tested here.

Per subject: train the judge, then the low-tier fidelity / NeuroZip pair
(exp_subjects.py protocol), and on all 16,000 single test trials compute the
per-channel and per-timepoint MSE of each codec. Statistic: r = log(MSE_NZ /
MSE_fid) per channel (or timepoint); negative = NeuroZip keeps it better than
fidelity does. These tests use reconstruction error only, so no judge grades
them (not circular).

  space: pref = mean r over the 13 occipito-temporal channels - mean r over the
         other 50; null = 10,000 random 13-channel sets; p = P(null <= obs).
  time:  pref = mean r inside a window - mean r outside it; null = every
         circular shift of the window; p = P(null <= obs). Windows: N170 true
         (148-200 ms), hackathon label (292-332 ms).

Results -> tests/results/SPATIAL.json; summary -> SPATIAL.md (with
--summarize).

Run:  python tests/exp_spatial.py --subjects sub-01 ...   then  --summarize
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from codec import EEGCodec
from exp_subjects import (C_LAT, HIDDEN, TIERS, LAMBDA_TASK, DEV, seed_all, load_subject,
                          train_judge, train_codec)

OUT = ROOT / "tests" / "results" / "SPATIAL.json"
CH_NAMES = ['Fp1', 'Fp2', 'AF7', 'AF3', 'AFz', 'AF4', 'AF8', 'F7', 'F5', 'F3', 'F1', 'Fz',
            'F2', 'F4', 'F6', 'F8', 'FT7', 'FC5', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4', 'FC6',
            'FT8', 'T7', 'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6', 'T8', 'TP7', 'CP5', 'CP3',
            'CP1', 'CPz', 'CP2', 'CP4', 'CP6', 'TP8', 'P9', 'P7', 'P5', 'P3', 'P1', 'Pz', 'P2',
            'P4', 'P6', 'P8', 'P10', 'PO7', 'PO3', 'POz', 'PO4', 'PO8', 'O1', 'Oz', 'O2', 'Iz']
VISUAL = ['O1', 'O2', 'Oz', 'Iz', 'PO7', 'PO8', 'PO3', 'PO4', 'POz', 'P7', 'P8', 'P9', 'P10']
T_MS = np.arange(250) * 4                       # 0..996 ms after picture onset
WINDOWS = {"N170_true_148_200ms": (148, 200), "hackathon_label_292_332ms": (292, 332)}
K = 10_000


@torch.no_grad()
def mse_maps(codec, x, batch=500):
    ch, tm, n = torch.zeros(63), torch.zeros(250), 0
    for i in range(0, x.shape[0], batch):
        xb = x[i:i + batch].to(DEV)
        e = (codec.decoder(torch.round(codec.encoder(xb))) - xb).pow(2).cpu()
        ch += e.mean(2).sum(0); tm += e.mean(1).sum(0); n += xb.shape[0]
    return (ch / n).numpy(), (tm / n).numpy()


def space_test(r, rng):
    vis = np.array([CH_NAMES.index(c) for c in VISUAL])
    mask = np.zeros(63, bool); mask[vis] = True
    obs = r[mask].mean() - r[~mask].mean()
    null = np.empty(K)
    for k in range(K):
        m = np.zeros(63, bool); m[rng.choice(63, len(vis), replace=False)] = True
        null[k] = r[m].mean() - r[~m].mean()
    return {"pref": float(obs), "p": float(((null <= obs).sum() + 1) / (K + 1)),
            "visual_log_ratio": float(r[mask].mean()), "other_log_ratio": float(r[~mask].mean())}


def time_test(r, lo, hi):
    m = (T_MS >= lo) & (T_MS <= hi)
    obs = r[m].mean() - r[~m].mean()
    null = np.array([r[np.roll(m, s)].mean() - r[~np.roll(m, s)].mean() for s in range(250)])
    return {"pref": float(obs), "p": float((null <= obs).mean()), "window_log_ratio": float(r[m].mean())}


def run_subject(subject, args, log):
    t0 = time.time()
    seed_all(args.seed)
    d = load_subject(subject)
    if args.judge_cap:
        from exp_multi_judge import subsample
        subsample(d, args.judge_cap, args.seed)
    proj = train_judge(d, args.judge_epochs, log=lambda s: None)
    n = d["x_train"].shape[0]
    idx = torch.randperm(n, generator=torch.Generator().manual_seed(args.seed))[: min(args.train_cap, n)].to(DEV)
    lam_rate = dict(TIERS)[args.tier]
    seed_all(args.seed)
    base = train_codec(EEGCodec(c_lat=C_LAT, hidden=HIDDEN, n_attn=0).to(DEV), d, proj, lam_rate, 0.0,
                       args.codec_epochs, idx)
    state = {k: v.clone() for k, v in base.state_dict().items()}
    fid = train_codec(base, d, proj, lam_rate, 0.0, args.codec_epochs, idx)
    nz = EEGCodec(c_lat=C_LAT, hidden=HIDDEN, n_attn=0).to(DEV); nz.load_state_dict(state)
    nz = train_codec(nz, d, proj, lam_rate, LAMBDA_TASK, args.codec_epochs, idx)
    res = {"tier": args.tier, "seed": args.seed}
    rng = np.random.default_rng(args.seed)
    for view in ("single", "avg80"):
        x, _ = d["views"][view]
        fch, ftm = mse_maps(fid, x)
        zch, ztm = mse_maps(nz, x)
        rch, rtm = np.log(zch / fch), np.log(ztm / ftm)
        res[view] = {"space": space_test(rch, rng),
                     "time": {w: time_test(rtm, *lh) for w, lh in WINDOWS.items()},
                     "log_ratio_per_channel": rch.round(5).tolist(),
                     "log_ratio_per_time": rtm.round(5).tolist()}
    s = res["single"]
    log(f"[{subject}] single: space pref={s['space']['pref']:+.4f} p={s['space']['p']:.4f} | "
        + " | ".join(f"{w}: {v['pref']:+.4f} p={v['p']:.3f}" for w, v in s["time"].items()))
    res["secs"] = round(time.time() - t0, 1)
    del d
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def summarize(path):
    res = json.loads(Path(path).read_text())
    runs = res["subjects"]; subs = sorted(runs)
    L = ["# Where NeuroZip keeps the signal: space and time, per subject", "",
         f"{len(subs)} subjects, {res['config']['tier']} tier, seed {res['config']['seed']}. "
         "r = log(MSE NeuroZip / MSE fidelity); negative = NeuroZip keeps that part better than fidelity. "
         "pref = mean r in the region minus mean r elsewhere (negative = region favored). "
         f"Space: 13 occipito-temporal channels vs {K:,} random 13-channel sets. "
         "Time: window vs all circular shifts. One-sided p. Reconstruction error only: no judge involved.", ""]
    for view in ("single", "avg80"):
        L += [f"## {view}", "", "| subject | space pref | space p | " +
              " | ".join(f"{w} pref | p" for w in WINDOWS) + " |",
              "|---|---|---|" + "---|---|" * len(WINDOWS)]
        for s in subs:
            v = runs[s][view]
            L.append(f"| {s} | {v['space']['pref']:+.4f} | {v['space']['p']:.4f} | "
                     + " | ".join(f"{v['time'][w]['pref']:+.4f} | {v['time'][w]['p']:.3f}" for w in WINDOWS) + " |")
        sp = np.array([runs[s][view]["space"]["pref"] for s in subs])
        L.append(f"| **favored in** | {(sp < 0).sum()}/{len(subs)} | p<0.05 in {sum(runs[s][view]['space']['p'] < 0.05 for s in subs)} | "
                 + " | ".join(f"{sum(runs[s][view]['time'][w]['pref'] < 0 for s in subs)}/{len(subs)} | "
                              f"p<0.05 in {sum(runs[s][view]['time'][w]['p'] < 0.05 for s in subs)}" for w in WINDOWS) + " |")
        L.append("")
    out = Path(path).with_suffix(".md")
    out.write_text("\n".join(L))
    print("\n".join(L))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--subjects", nargs="+", default=[f"sub-{i:02d}" for i in range(1, 11)])
    a.add_argument("--tier", default="low", choices=[t for t, _ in TIERS])
    a.add_argument("--judge_epochs", type=int, default=12)
    a.add_argument("--codec_epochs", type=int, default=6)
    a.add_argument("--train_cap", type=int, default=32000)
    a.add_argument("--judge_cap", type=int, default=0, help="smoke tests only")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", type=str, default=str(OUT))
    a.add_argument("--force", action="store_true")
    a.add_argument("--summarize", action="store_true")
    args = a.parse_args()
    if args.summarize:
        return summarize(args.out)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    allres = json.loads(out.read_text()) if out.exists() else {}
    allres["config"] = {**vars(args), "visual_channels": VISUAL, "windows_ms": WINDOWS, "K": K,
                        "time_axis": "0..996 ms after onset, 4 ms/sample"}
    log = lambda s: print(s, flush=True)
    for s in args.subjects:
        if s in allres.get("subjects", {}) and not args.force:
            log(f"[{s}] already done; skipping"); continue
        allres.setdefault("subjects", {})[s] = run_subject(s, args, log)
        out.write_text(json.dumps(allres, indent=1))
        log(f"[{s}] done in {allres['subjects'][s]['secs']}s")


if __name__ == "__main__":
    main()
