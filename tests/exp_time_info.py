"""How much picture information each codec keeps in each time window, per subject.

Why. Waveform error (exp_spatial.py) is a poor probe of the N170: on single
trials ~95% of the signal power in the 148-200 ms window is trial noise and
only ~4% is picture-specific, so a real difference in picture information
shows up as a ~1.5% difference in error. This script measures the information
directly.

Per subject: train the judge and the low-tier fidelity / NeuroZip pair
(exp_subjects.py protocol). Then, for every 52 ms window (13 samples; the 250
samples are 0..996 ms after picture onset), fit a ridge decoder EEG->CLIP on
the RAW train split (window averaged to one value per channel, 63 features),
and score image top-5 (200-way) on all 16,000 single test trials and on the
200 80-rep averages for raw EEG, fidelity and NeuroZip reconstructions. The
decoder never sees a codec or a test image, so it is neither circular nor
stimulus-confounded.

Results -> tests/results/TIME_INFO.json; --summarize -> TIME_INFO.md.

Run:  python tests/exp_time_info.py --subjects sub-01 ...   then  --summarize
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from math import comb
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from codec import EEGCodec
from exp_subjects import (C_LAT, HIDDEN, TIERS, LAMBDA_TASK, DEV, seed_all, load_subject,
                          train_judge, train_codec, topk)

OUT = ROOT / "tests" / "results" / "TIME_INFO.json"
WIN = 13                                   # samples per window = 52 ms
STARTS = list(range(0, 250 - WIN + 1, WIN))  # 19 windows, 0..988 ms
RIDGE_LAMBDA = 1e2
N170 = (104, 208)                          # windows whose span lies inside 104-208 ms


@torch.no_grad()
def recon(codec, x, batch=1000):
    return torch.cat([codec.decoder(torch.round(codec.encoder(x[i:i + batch].to(DEV)))).cpu()
                      for i in range(0, x.shape[0], batch)])


@torch.no_grad()
def window_scores(d, versions):
    """versions: {name: {view: (x, row)}} -> {view: {name: [top5 per window]}}"""
    xtr = d["x_train"]
    ytr = F.normalize(d["t_train"], dim=-1).double()
    out = {v: {k: [] for k in versions} for v in ("single", "avg80")}
    for s0 in STARTS:
        f = lambda z: z[:, :, s0:s0 + WIN].float().mean(2).double()
        A = torch.cat([f(xtr[i:i + 8192]) for i in range(0, xtr.shape[0], 8192)])
        mu = A.mean(0); A = A - mu
        W = torch.linalg.solve(A.T @ A + RIDGE_LAMBDA * torch.eye(A.shape[1], device=A.device, dtype=A.dtype),
                               A.T @ ytr).float()
        for k, views in versions.items():
            for v, (x, row) in views.items():
                e = torch.cat([((f(x[i:i + 4096].to(DEV)) - mu).float() @ W).cpu()
                               for i in range(0, x.shape[0], 4096)])
                out[v][k].append(topk(e, d["img_gallery"], row)["top5"])
    return out


def run_subject(subject, args, log):
    t0 = time.time()
    seed_all(args.seed)
    d = load_subject(subject)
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
    raw = {v: d["views"][v] for v in ("single", "avg80")}
    versions = {"raw": raw,
                "fidelity": {v: (recon(fid, x), r) for v, (x, r) in raw.items()},
                "neurozip": {v: (recon(nz, x), r) for v, (x, r) in raw.items()}}
    res = {"tier": args.tier, "seed": args.seed, "window_start_ms": [4 * s for s in STARTS],
           "window_ms": 4 * WIN, "top5": window_scores(d, versions)}
    s = res["top5"]["single"]
    nw = [i for i, s0 in enumerate(STARTS) if 4 * s0 >= N170[0] and 4 * (s0 + WIN) <= N170[1]]
    log(f"[{subject}] single-trial top5 in N170 windows: raw {np.mean([s['raw'][i] for i in nw]):.3f} "
        f"fid {np.mean([s['fidelity'][i] for i in nw]):.3f} nz {np.mean([s['neurozip'][i] for i in nw]):.3f}")
    res["secs"] = round(time.time() - t0, 1)
    del d
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def sign_p(k, n):
    return min(1.0, 2 * sum(comb(n, i) for i in range(max(k, n - k), n + 1)) / 2 ** n)


def summarize(path):
    paths = sorted(Path(path).parent.glob("TIME_INFO*.json"))
    runs = {}
    for p in paths:
        if p.name == "TIME_INFO.json" and len(paths) > 1:
            continue
        runs.update(json.loads(p.read_text())["subjects"])
    Path(path).write_text(json.dumps({"subjects": runs}, indent=1))
    subs = sorted(runs)
    starts = runs[subs[0]]["window_start_ms"]; wms = runs[subs[0]]["window_ms"]
    L = ["# Picture information kept per time window", "",
         f"{len(subs)} subjects, {runs[subs[0]]['tier']} tier. Ridge decoder per {wms} ms window, trained on raw "
         "train EEG only (never sees a codec or a test image). Image top-5, 200-way, chance 2.5%. "
         "Kept = (codec − chance) / (raw − chance), computed on the group means. "
         "Wins and p: NeuroZip vs fidelity per subject, two-sided sign test.", ""]
    for v in ("single", "avg80"):
        L += [f"## {v}", "",
              "| window (ms) | raw | fidelity | NeuroZip | fidelity kept | NeuroZip kept | NZ − fid | NZ wins | p |",
              "|---|---|---|---|---|---|---|---|---|"]
        for i, s0 in enumerate(starts):
            r = np.array([runs[s]["top5"][v]["raw"][i] for s in subs])
            f = np.array([runs[s]["top5"][v]["fidelity"][i] for s in subs])
            z = np.array([runs[s]["top5"][v]["neurozip"][i] for s in subs])
            ch = 0.025
            keep = lambda a: f"{100 * (a.mean() - ch) / (r.mean() - ch):.0f}%" if r.mean() - ch > 0.005 else "–"
            k = int((z > f).sum()); ties = int((z == f).sum())
            mark = "  (N170)" if s0 >= N170[0] and s0 + wms <= N170[1] else ""
            L.append(f"| {s0}–{s0 + wms}{mark} | {100 * r.mean():.1f} | {100 * f.mean():.1f} | {100 * z.mean():.1f} | "
                     f"{keep(f)} | {keep(z)} | {100 * (z - f).mean():+.2f} | {k}/{len(subs) - ties} | "
                     f"{sign_p(k, len(subs) - ties):.3f} |")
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
    allres["config"] = {**vars(args), "window_samples": WIN, "ridge_lambda": RIDGE_LAMBDA,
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
