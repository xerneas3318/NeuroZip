"""Cross-subject hybrid: train the DCT-base + NeuroZip-residual codec on 9 subjects, test on the 10th.

Best extreme-rate configuration (DCT keep 8 / step 2 base, RQ 256x2 residual + post-filter, ~235x).
Training pool: 8,000 random train epochs from each of the 9 other subjects (z-scored per subject).
Feature matching runs each training epoch through ITS OWN subject's frozen CLIP judge (the seed-0
exp_rd judges), so no judge for the held-out subject is ever used in training. The held-out subject
contributes nothing but its own channel normalization at encode time.
Evaluated on the held-out subject's test set with its own evaluators (NICE / linear / held-out
classifier), the same protocol as every other result. Compare with the within-subject codec
(results/hybrid2_keep8) and DCT.
Results: grant/results/hybrid_xsub/<heldout>.json
"""
import math, sys, time, torch
import numpy as np
import torch.nn.functional as F
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nzlab as L
from exp_hybrid import load_judges
from exp_hybrid2 import CondRQHybrid
from exp_pooled import pooled_data

import os
MOD = os.environ.get("NZ_MOD", "eeg")               # eeg | meg (exp_hybrid reads the same variable for judges)
SUBS = [f"sub-{i:02d}" for i in range(1, 11 if MOD == "eeg" else 5)]
C, T = (63, 250) if MOD == "eeg" else (271, 201)
PER = int(os.environ.get("NZ_XS_PER", "8000"))      # train epochs per training subject
KEEP = int(os.environ.get("NZ_XS_KEEP", "8"))       # DCT base keep
SEED = int(os.environ.get("NZ_XS_SEED", "0"))      # codec + pool-sampling seed
DIR = "hybrid_xsub" + ("" if PER == 8000 else f"_per{PER}") + ("" if KEEP == 8 else f"_keep{KEEP}") + ("" if SEED == 0 else f"_s{SEED}") + ("" if MOD == "eeg" else "_meg")
# NOTE: folds run from one cached 10-subject pool (rows of the held-out subject are excluded by index);
# the per-subject epoch sample therefore differs from the first 8,000-epoch run (which loaded 9 per fold).


def train(m, P, judges, epochs, seed, lr, feat, idx):
    """idx: global row indices of the training pool (held-out subject excluded)."""
    L.seed_all(seed)
    m = m.to(L.DEV).train()
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    n = idx.numel(); batch = 256
    steps = epochs * math.ceil(n / batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    for _ in range(epochs):
        for b in L.batches(n, batch, True):
            sel = idx[b.to(L.DEV)]
            x = L.getx(P, sel)
            xh, commit = m(x)
            loss = F.mse_loss(xh, x) + 0.25 * commit
            if feat:
                sid = P["sid"][sel]
                tl = 0.0
                for k in sid.unique().tolist():
                    mk = sid == k
                    j = judges[k]
                    with torch.no_grad():
                        tgt = j(x[mk])
                    tl = tl + mk.float().sum() * (1 - F.cosine_similarity(j(xh[mk]), tgt, dim=-1)).mean()
                loss = loss + 3.0 * tl / x.shape[0]
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
            opt.step(); sched.step()
    return m.eval()


_POOL = {}


def pooled_data_lowmem(subjects, per_subject, seed):
    """Same rows / normalization as exp_pooled.pooled_data, but written into one preallocated fp16 buffer
    (no list + torch.cat, which doubles peak RAM: 32k epochs x 10 subjects OOM-killed the original)."""
    if MOD == "eeg":
        fe = L._clip_feats("train")["img_features"]
    else:
        fe = torch.load(L.MEG_DIR.parent / "ViT-B-32_features_train.pt", weights_only=False)["img_features"]
    root = L.EEG_DIR if MOD == "eeg" else L.MEG_DIR
    n = len(subjects) * per_subject
    x = torch.empty((n, C, T), dtype=torch.float16)
    ti, sid = [], []
    for k, s in enumerate(subjects):
        tr = torch.load(root / s / "train.pt", weights_only=False, map_location="cpu")
        xs = np.asarray(tr["eeg"] if "eeg" in tr else tr["meg"])
        if xs.ndim == 3:
            xs = xs[:, None]
        N, R = xs.shape[:2]
        sub = xs[::8].astype(np.float32)
        mean = sub.mean(axis=(0, 1, 3)); std = sub.std(axis=(0, 1, 3)) + 1e-6
        del sub
        allp = np.asarray(tr["img"], dtype=object).astype(str)
        allp = (np.repeat(allp[:, None], R, axis=1) if allp.ndim == 1 and len(allp) == N else allp).reshape(-1)
        valid = np.flatnonzero(np.array([p in fe for p in allp]))      # rows with a CLIP feature (MEG drops a few)
        g = np.random.default_rng(seed + k)
        sel = np.sort(valid[g.choice(len(valid), per_subject, replace=False)])
        flat = xs.reshape(N * R, C, T)
        for i in range(0, per_subject, 4000):
            blk = flat[sel[i:i + 4000]].astype(np.float32)
            x[k * per_subject + i: k * per_subject + i + blk.shape[0]] = torch.from_numpy(
                (blk - mean[None, :, None]) / std[None, :, None]).half()
        paths = allp[sel]
        ti.append(torch.stack([fe[str(p)].float() for p in paths]))
        sid.append(torch.full((per_subject,), k, dtype=torch.long))
        del tr, xs, flat
        L.log(f"  pooled(lowmem): loaded {s}")
    return {"x_train": x.pin_memory() if n * C * T * 2 < 8e9 else x,
            "t_img": torch.cat(ti).to(L.DEV), "sid": torch.cat(sid).to(L.DEV)}


def pool():
    """All 10 subjects loaded once per process; folds select rows by subject id."""
    if not _POOL:
        _POOL["P"] = (pooled_data_lowmem if (PER > 16000 or MOD != "eeg") else pooled_data)(SUBS, PER, seed=SEED * 100)
        _POOL["judges"] = [load_judges(s, C, T)[0]["attn"] for s in SUBS]
    return _POOL["P"], _POOL["judges"]


def main(held):
    out = L.RESULTS / DIR / f"{held}.json"
    if out.exists() and "secs" in L.json.loads(out.read_text()):
        return
    t0 = time.time()
    tr_subs = [s for s in SUBS if s != held]
    P, judges = pool()
    idx = (P["sid"] != SUBS.index(held)).nonzero().squeeze(1)
    g = torch.Generator().manual_seed(0)
    samp = idx[torch.randperm(idx.numel(), generator=g)[:20000].to(idx.device)].sort().values.cpu()
    std = L.DCTCodec.fit_std(P["x_train"][samp], T, KEEP)
    dct = L.DCTCodec(T, KEEP, 2.0, std)

    d = L.load_dataset(held, MOD)
    J, _ = load_judges(held, C, T)
    clf = L.train_classifier(d, seed=300)
    xv = {v: x for v, (x, _) in d["views"].items()}
    hv = d["holdout_views"]
    base_bpp = dct.rate_bpp(xv["single"])
    # keep only the eval pieces of the held-out subject; free its train set
    d["x_train"] = None
    torch.cuda.empty_cache()

    def score(m):
        xh, bpp = {}, None
        for v, x in xv.items():
            xh[v], b = L.reconstruct(m, x)
            if v == "single":
                bpp = float(np.mean(b))
        hold = {k: (L.reconstruct(m, x)[0], r) for k, (x, r) in hv.items()}
        xh.update(L.ct_views(xh["single"], d))
        r = L.evaluate_recon(xh, d, J, clf, xv, hold_views=hold)
        r["bpp"] = bpp
        return r

    mk = lambda: CondRQHybrid(L.RVQCodec(C, T, depth=2, K=256), dct, base_bpp, C)
    L.seed_all(SEED)
    warm = train(mk(), P, judges, 5, SEED * 10, 2e-3, False, idx)
    st = {k: v.clone() for k, v in warm.state_dict().items()}
    res = {"heldout": held, "train_subjects": tr_subs, "per_subject": PER, "keep": KEEP}
    for obj, feat in (("fid", False), ("nz_feat", True)):
        m = mk().to(L.DEV); m.load_state_dict(st)
        m = train(m, P, judges, 5, SEED * 10 + 1, 1e-3, feat, idx)
        r = score(m)
        res[obj] = r
        s = r["single"]
        L.log(f"xsub {held} {obj:7s} bpp={r['bpp']:.4f} mse={s['mse']:.3f} nice={s['nice']['img_top5']:.3f} "
              f"lin={s['lin']['img_top5']:.3f} clf={r['holdout']['single_unseen']:.3f}")
        L.save_json(res, out)
    res["secs"] = time.time() - t0
    L.save_json(res, out)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        main(s)
        torch.cuda.empty_cache()
