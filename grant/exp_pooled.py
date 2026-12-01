"""WS1 cross-subject + WS3 scale: subject-adapter judge and pooled codecs.

LOSO fold for held-out subject S (train subjects = the other 9):
  1. Pooled judge: shared attention projector behind a per-subject 63x63
     "subject layer" (identity init; Defossez et al. 2023 style), InfoNCE to
     CLIP on the 9 subjects' train data.
       zero-shot on S : subject layer = mean of the 9 learned layers
       calibrated on S: freeze the shared body, fit only S's subject layer on
                        S's labeled TRAIN split (calibration session), 2 epochs
  2. Pooled codecs (one model for 9 people, never sees S): fidelity vs
     NeuroZip (task loss through the pooled judge, each train epoch routed
     through its own subject layer). Applied to S's test EEG.
  3. Scored on S with S-specific independent evaluators trained only on S's
     raw data (NICE judge on S train split, held-out classifier on S test reps)
     plus the calibrated pooled judge. This asks the deployment question:
     does a codec trained on other people keep a new wearer's decodable content?
  4. Reference: a within-subject codec pair trained on S's own data with S's
     own judge at the same lambda (the ceiling for transfer).

Results: grant/results/pooled/loso_<S>_s<seed>.json
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nzlab as L

ALL = [f"sub-{i:02d}" for i in range(1, 11)]


class SubjectJudge(nn.Module):
    def __init__(self, n_sub, C=63):
        super().__init__()
        self.sub = nn.Parameter(torch.eye(C)[None].repeat(n_sub, 1, 1))
        self.body = L.make_attn_judge(C)
        self.active = None            # set to a (C,C) matrix for single-subject use

    def forward(self, x, sid=None):
        W = self.sub[sid] if sid is not None else self.active
        if W.dim() == 2:
            x = torch.einsum("oc,bct->bot", W, x)
        else:
            x = torch.einsum("boc,bct->bot", W, x)
        return self.body(x)


class Bound(nn.Module):
    """Expose a SubjectJudge with a fixed subject layer as a plain judge."""

    def __init__(self, sj, W):
        super().__init__()
        self.sj = sj
        self.register_buffer("W", W.detach().clone())

    def forward(self, x):
        return self.sj.body(torch.einsum("oc,bct->bot", self.W, x))


def pooled_data(subjects, per_subject, seed):
    """Light loader: only `per_subject` random train epochs per subject,
    z-scored with that subject's own train-split channel stats."""
    fe = L._clip_feats("train")["img_features"]
    xs, ti, sid = [], [], []
    for k, s in enumerate(subjects):
        tr = torch.load(L.EEG_DIR / s / "train.pt", weights_only=False, map_location="cpu")
        x = np.asarray(tr["eeg"])                                  # (N,R,C,T) fp16
        N, R, C, T = x.shape
        sub = x[::8].astype(np.float32)                            # stats from 1/8 of images
        mean = sub.mean(axis=(0, 1, 3)); std = sub.std(axis=(0, 1, 3)) + 1e-6
        del sub
        g = np.random.default_rng(seed + k)
        sel = np.sort(g.choice(N * R, per_subject, replace=False))
        flat = x.reshape(N * R, C, T)[sel].astype(np.float32)
        flat = (flat - mean[None, :, None]) / std[None, :, None]
        xs.append(torch.from_numpy(flat).half())
        paths = np.asarray(tr["img"]).reshape(-1)[sel]
        ti.append(torch.stack([fe[str(p)].float() for p in paths]))
        sid.append(torch.full((per_subject,), k, dtype=torch.long))
        del tr, x, flat
        L.log(f"  pooled: loaded {s}")
    x = torch.cat(xs).pin_memory()
    return {"x_train": x, "t_img": torch.cat(ti).to(L.DEV), "sid": torch.cat(sid).to(L.DEV)}


def train_pooled_judge(P, n_sub, epochs, seed, batch=256, lr=5e-4):
    L.seed_all(seed)
    m = SubjectJudge(n_sub).to(L.DEV).train()
    opt = torch.optim.AdamW([{"params": m.body.parameters(), "weight_decay": 1e-4},
                             {"params": [m.sub], "weight_decay": 0.0}], lr=lr)
    n = P["x_train"].shape[0]
    steps = epochs * math.ceil(n / batch)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    for _ in range(epochs):
        for b in L.batches(n, batch, True):
            bd = b.to(L.DEV)
            loss = L.info_nce(m(L.getx(P, b), P["sid"][bd]), P["t_img"][bd])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step(); sch.step()
    return L.freeze(m)


def calibrate(sj, d, epochs=2, seed=0, batch=256, lr=1e-3):
    """Fit only a new subject layer on S's labeled train split."""
    L.seed_all(seed)
    W = nn.Parameter(sj.sub.detach().mean(0).clone())
    opt = torch.optim.Adam([W], lr=lr)
    n = d["x_train"].shape[0]
    for _ in range(epochs):
        for b in L.batches(n, batch, True):
            x = torch.einsum("oc,bct->bot", W, L.getx(d, b))
            loss = L.info_nce(sj.body(x), d["t_img"][b.to(L.DEV)])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return W.detach()


def train_pooled_codec(P, sj, lam, lam_task, epochs, seed, init=None, batch=256, lr=2e-3):
    L.seed_all(seed)
    c = L.Codec().to(L.DEV)
    if init is not None:
        c.load_state_dict(init)
    c.train()
    opt = torch.optim.Adam(c.parameters(), lr=lr)
    n = P["x_train"].shape[0]
    steps = epochs * math.ceil(n / batch)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    for _ in range(epochs):
        for b in L.batches(n, batch, True):
            bd = b.to(L.DEV)
            x = L.getx(P, b)
            xh, bpp = c(x)
            loss = F.mse_loss(xh, x) + lam * bpp
            if lam_task > 0:
                tgt = F.normalize(P["t_img"][bd], dim=-1)
                loss = loss + lam_task * (1 - F.cosine_similarity(sj(xh, P["sid"][bd]), tgt, dim=-1)).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(c.parameters(), 5.0)
            opt.step(); sch.step()
    return c.eval()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--heldout", nargs="+", default=["sub-02", "sub-05", "sub-08", "sub-10", "sub-01"])
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--per_subject", type=int, default=16000)
    a.add_argument("--judge_epochs", type=int, default=8)
    a.add_argument("--codec_epochs", type=int, default=3)
    a.add_argument("--lams", nargs="+", type=float, default=[0.05, 0.005])
    args = a.parse_args()
    for S in args.heldout:
        fold(S, args)


def fold(S, args):
    out = L.RESULTS / "pooled" / f"loso_{S}_s{args.seed}.json"
    if out.exists():
        return
    t0 = time.time()
    train_subs = [s for s in ALL if s != S]
    P = pooled_data(train_subs, args.per_subject, args.seed)
    L.log(f"[LOSO {S}] pooled {tuple(P['x_train'].shape)} ({time.time()-t0:.0f}s)")
    sj = train_pooled_judge(P, len(train_subs), args.judge_epochs, args.seed)
    L.log(f"[LOSO {S}] pooled judge trained ({time.time()-t0:.0f}s)")

    d = L.load_dataset(S, extra_views=False)
    C, T = d["C"], d["T"]
    W0 = sj.sub.detach().mean(0)
    W1 = calibrate(sj, d, seed=args.seed)
    J = {"pool0": L.freeze(Bound(sj, W0)), "poolcal": L.freeze(Bound(sj, W1)),
         "own": L.train_judge(L.make_attn_judge(C, n_t=T), d, "img", 12, seed=args.seed),
         "nice": L.train_judge(L.NICEJudge(C, T), d, "img", 12, lr=3e-4, seed=args.seed + 100)}
    clf = L.train_classifier(d, seed=args.seed + 300)
    xv = {v: x for v, (x, _) in d["views"].items()}
    hv = d["holdout_views"]
    res = {"heldout": S, "train_subjects": train_subs, "config": vars(args),
           "raw": L.evaluate_recon(xv, d, J, clf, None, hold_views=hv)}
    rs = res["raw"]["single"]
    L.log(f"[LOSO {S}] raw single img5 pool0={rs['pool0']['img_top5']:.3f} "
          f"poolcal={rs['poolcal']['img_top5']:.3f} own={rs['own']['img_top5']:.3f} "
          f"nice={rs['nice']['img_top5']:.3f}")

    def score(m):
        xh, bpp = {}, None
        for v, x in xv.items():
            xh[v], b = L.reconstruct(m, x)
            if v == "single":
                bpp = float(np.mean(b))
        hold = {k: (L.reconstruct(m, x)[0], r) for k, (x, r) in hv.items()}
        r = L.evaluate_recon(xh, d, J, clf, xv, hold_views=hold)
        r["bpp"] = bpp
        return r

    res["codecs"] = {}
    for lam in args.lams:
        base = train_pooled_codec(P, sj, lam, 0, args.codec_epochs, args.seed)
        st = {k: v.clone() for k, v in base.state_dict().items()}
        fid = train_pooled_codec(P, sj, lam, 0, args.codec_epochs, args.seed + 1, init=st, lr=1e-3)
        nz = train_pooled_codec(P, sj, lam, 3.0, args.codec_epochs, args.seed + 1, init=st, lr=1e-3)
        # within-subject reference pair on S's own data with S's own judge
        L.seed_all(args.seed)
        wb = L.train_codec(L.Codec(C, T), d, lam, (), 5, seed=args.seed)
        wst = {k: v.clone() for k, v in wb.state_dict().items()}
        wfid = L.train_codec(wb, d, lam, (), 5, seed=args.seed + 1, lr=1e-3)
        wnz = L.Codec(C, T).to(L.DEV); wnz.load_state_dict(wst)
        wnz = L.train_codec(wnz, d, lam, [(J["own"], "img", 3.0)], 5, seed=args.seed + 1, lr=1e-3)
        ent = {k: score(m) for k, m in (("pool_fid", fid), ("pool_nz", nz),
                                        ("own_fid", wfid), ("own_nz", wnz))}
        res["codecs"][str(lam)] = ent
        for k, r in ent.items():
            s = r["single"]
            L.log(f"[LOSO {S}] lam={lam} {k:8s} bpp={r['bpp']:.3f} mse={s['mse']:.3f} img5 "
                  f"own={s['own']['img_top5']:.3f} nice={s['nice']['img_top5']:.3f} "
                  f"poolcal={s['poolcal']['img_top5']:.3f} clf={r['holdout']['single_unseen']:.3f}")
        res["secs"] = time.time() - t0
        L.save_json(res, out)
    del P, d
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
