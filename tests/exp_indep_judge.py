"""Repeated-stimulus-confound control: score codecs with independent,
stimulus-disjoint judges.

Why. Kilgallen, Pearlmutter & Siskind (arXiv 2508.00531) show EEG decoding is
inflated when a model is evaluated on new repetitions of stimuli it was trained
on ("the reuse of stimuli to evaluate a model when they have been previously
used to train it"). Our --holdout classifier (exp_subjects.py) is exactly that
protocol: trained on 60 reps of the 200 test images, scored on the other 20.
The judge-based retrieval is stimulus-disjoint (judge trained on the 16,540
train images, scored zero-shot on 200 unseen test images) but circular (the
codec was trained through that judge).

This script removes both problems at once. Every codec is scored by:
  A  attn projector  -- the judge the NeuroZip codec trained through (circular, reference)
  B  conv projector  -- n_attn=0, different seed, trained on train images only
  C  ridge EEG->CLIP -- linear, closed form; lambda picked on an image-grouped
                        slice of TRAIN (never on test)
B and C never see a codec and never see a test image, so they are neither
circular nor stimulus-confounded. Codec protocol is identical to
exp_subjects.py (fidelity E epochs, then branch fidelity +E vs NeuroZip +E).

Run:  python tests/exp_indep_judge.py --subjects sub-01 ... [--seed 0]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import data as td
from clip_proj import EEGProjector, info_nce
from codec import EEGCodec
from exp_subjects import (C_LAT, HIDDEN, N_CH, N_T, BPP_FACTOR, TIERS, LAMBDA_TASK, DEV,
                          seed_all, batches, load_subject, train_judge, train_codec, topk)

OUT = ROOT / "tests" / "results" / "INDEP_JUDGE.json"
VIEWS = ("avg80", "single")
POOL = 5                                   # ridge: 250 -> 50 timepoints, 3150 features
RIDGE_LAMBDAS = [1e1, 1e2, 1e3, 1e4, 1e5]


def train_conv_judge(d, epochs, seed, batch=256, log=print):
    seed_all(seed)
    proj = EEGProjector(hidden=HIDDEN, n_attn=0).to(DEV).train()
    opt = torch.optim.AdamW(proj.parameters(), lr=5e-4, weight_decay=1e-4)
    n = d["x_train"].shape[0]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * math.ceil(n / batch))
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        for b in batches(n, batch, shuffle=True, gen=g):
            loss = info_nce(proj(d["x_train"][b].float()), d["t_train"][b])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0)
            opt.step(); sched.step()
    proj.eval()
    for p in proj.parameters():
        p.requires_grad_(False)
    return proj


class Ridge(nn.Module):
    def __init__(self, W, mu):
        super().__init__()
        self.register_buffer("W", W); self.register_buffer("mu", mu)

    def feats(self, x):
        return F.avg_pool1d(x, POOL).flatten(1)

    def forward(self, x):
        return F.normalize((self.feats(x) - self.mu) @ self.W, dim=-1)


@torch.no_grad()
def train_ridge(d, log=print):
    """Closed-form ridge to unit-norm CLIP targets. Lambda chosen by retrieval
    top-5 on a 10% image-grouped held-out slice of TRAIN (train rows are
    image-major with 4 reps each, so grouping by row//4 keeps all reps of an
    image on one side)."""
    x, t = d["x_train"], F.normalize(d["t_train"], dim=-1)
    n = x.shape[0]
    img = torch.arange(n, device=DEV) // 4
    n_img = int(img.max()) + 1
    val_img = torch.randperm(n_img, generator=torch.Generator().manual_seed(0))[: n_img // 10].to(DEV)
    is_val = torch.isin(img, val_img)
    tmp = Ridge(torch.zeros(1), torch.zeros(1))

    def gram(mask):
        idx = mask.nonzero().squeeze(1)
        D = N_CH * (N_T // POOL)
        s, XtX, XtY = torch.zeros(D, device=DEV, dtype=torch.float64), \
            torch.zeros(D, D, device=DEV, dtype=torch.float64), \
            torch.zeros(D, t.shape[1], device=DEV, dtype=torch.float64)
        for i in range(0, idx.numel(), 4096):
            b = idx[i:i + 4096]
            f = tmp.feats(x[b].float()).double()
            s += f.sum(0); XtX += f.t() @ f; XtY += f.t() @ t[b].double()
        m = idx.numel(); mu = s / m
        XtX -= m * torch.outer(mu, mu)
        XtY -= m * torch.outer(mu, t[idx].double().mean(0))
        return XtX, XtY, mu

    XtX, XtY, mu = gram(~is_val)
    vidx = is_val.nonzero().squeeze(1)
    vf = tmp.feats(x[vidx].float()).double() - mu
    # per-image gallery for validation retrieval (one CLIP vector per image)
    vimg = img[vidx]
    uniq, inv = torch.unique(vimg, return_inverse=True)
    gal = torch.zeros(uniq.numel(), t.shape[1], device=DEV)
    gal[inv] = t[vidx]
    best = None
    I = torch.eye(XtX.shape[0], device=DEV, dtype=torch.float64)
    for lam in RIDGE_LAMBDAS:
        W = torch.linalg.solve(XtX + lam * I, XtY)
        emb = F.normalize((vf @ W).float(), dim=-1)
        # retrieval among all ~1.6k held-out train images (harder than 200-way)
        sims = emb @ F.normalize(gal, dim=-1).t()
        acc = (sims.topk(5, dim=-1).indices == inv[:, None]).any(1).float().mean().item()
        log(f"  [ridge] lambda={lam:g} train-val top5 (over {uniq.numel()} imgs)={acc:.4f}")
        if best is None or acc > best[0]:
            best = (acc, lam)
    lam = best[1]
    XtX, XtY, mu = gram(torch.ones_like(is_val))
    W = torch.linalg.solve(XtX + lam * I, XtY).float()
    log(f"  [ridge] chose lambda={lam:g}")
    return Ridge(W, mu.float()).to(DEV).eval(), lam


@torch.no_grad()
def score(judges, x, row, d, codec=None, batch=512):
    embs = {k: [] for k in judges}
    se, bits, n = 0.0, 0.0, 0
    for i in range(0, x.shape[0], batch):
        xb = x[i:i + batch].to(DEV)
        if codec is not None:
            yq = torch.round(codec.encoder(xb))
            xh = codec.decoder(yq)
            se += F.mse_loss(xh, xb, reduction="sum").item()
            bits += codec.prior.bits(yq).item() * xb.shape[0]
            xb = xh
        n += xb.shape[0]
        for k, j in judges.items():
            embs[k].append(j(xb).cpu())
    out = {k: topk(torch.cat(v), d["img_gallery"], row) for k, v in embs.items()}
    if codec is not None:
        out["mse"] = round(se / (n * N_CH * N_T), 5)
        out["bpp"] = round(bits / n * BPP_FACTOR, 4)
    return out


def run_subject(subject, args, log):
    t0 = time.time()
    seed_all(args.seed)
    d = load_subject(subject)
    projA = train_judge(d, args.judge_epochs, log=lambda s: None)
    projB = train_conv_judge(d, args.judge_epochs, seed=args.seed + 1000)
    ridge, lam = train_ridge(d, log=log)
    judges = {"A_attn_circular": projA, "B_conv_indep": projB, "C_ridge_indep": ridge}
    res = {"seed": args.seed, "ridge_lambda": lam,
           "ceiling_raw": {v: score(judges, x, row, d) for v, (x, row) in
                           ((v, d["views"][v]) for v in VIEWS)}}
    log(f"[{subject}] ceiling {json.dumps(res['ceiling_raw'])}")

    n = d["x_train"].shape[0]
    g = torch.Generator().manual_seed(args.seed)
    idx = torch.randperm(n, generator=g)[: min(args.train_cap, n)].to(DEV)
    res["tiers"] = {}
    for tag, lam_rate in TIERS:
        seed_all(args.seed)
        base = train_codec(EEGCodec(c_lat=C_LAT, hidden=HIDDEN, n_attn=0).to(DEV),
                           d, projA, lam_rate, 0.0, args.codec_epochs, idx)
        state = {k: v.clone() for k, v in base.state_dict().items()}
        fid = train_codec(base, d, projA, lam_rate, 0.0, args.codec_epochs, idx)
        nz = EEGCodec(c_lat=C_LAT, hidden=HIDDEN, n_attn=0).to(DEV)
        nz.load_state_dict(state)
        nz = train_codec(nz, d, projA, lam_rate, LAMBDA_TASK, args.codec_epochs, idx)
        r = {"fidelity": {}, "neurozip": {}}
        for name, c in (("fidelity", fid), ("neurozip", nz)):
            for v in VIEWS:
                x, row = d["views"][v]
                r[name][v] = score(judges, x, row, d, c)
            r[name]["bpp"] = r[name]["avg80"]["bpp"]
        res["tiers"][tag] = r
        log(f"[{subject}] {tag}: bpp fid={r['fidelity']['bpp']} nz={r['neurozip']['bpp']} | single top5 "
            + " ".join(f"{k}: fid={r['fidelity']['single'][k]['top5']:.3f} nz={r['neurozip']['single'][k]['top5']:.3f}"
                       for k in judges))
    res["secs"] = round(time.time() - t0, 1)
    del d
    torch.cuda.empty_cache()
    return res


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--subjects", nargs="+", default=[f"sub-{i:02d}" for i in range(1, 11)])
    a.add_argument("--judge_epochs", type=int, default=12)
    a.add_argument("--codec_epochs", type=int, default=6)
    a.add_argument("--train_cap", type=int, default=32000)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", type=str, default=str(OUT))
    a.add_argument("--force", action="store_true")
    args = a.parse_args()
    out = Path(args.out)
    allres = json.loads(out.read_text()) if out.exists() else {}
    allres["config"] = {**vars(args), "tiers": TIERS, "lambda_task": LAMBDA_TASK,
                        "ridge_pool": POOL, "ridge_lambdas": RIDGE_LAMBDAS}
    log = lambda s: print(s, flush=True)
    for s in args.subjects:
        if s in allres.get("subjects", {}) and not args.force:
            log(f"[{s}] already done; skipping"); continue
        allres.setdefault("subjects", {})[s] = run_subject(s, args, log)
        out.write_text(json.dumps(allres, indent=1))
        log(f"[{s}] done in {allres['subjects'][s]['secs']}s")


if __name__ == "__main__":
    main()
