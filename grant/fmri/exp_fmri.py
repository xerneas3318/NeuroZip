"""WS4 modality transfer: THINGS-fMRI single-trial betas, full training set.

Mirrors grant/exp_rd.py (EEG) on fMRI. Per (subject, seed):
  data     prep_fmri.py output: visual-cortex voxels, 8,740 train trials (one per
           train image), 100 test images x 12 reps. Voxels z-scored w/ train stats.
  targets  CLIP ViT-B/32 vectors per trial (see prep_fmri.py / FMRI_RESULTS.md for
           whether image or concept-text features were used). Test gallery = the
           100 test stimuli's targets (100-way retrieval).
  judge    mlp   : 2-layer MLP voxel->CLIP, InfoNCE against the full train-target
                   gallery (unique targets as classes). The TRAINING judge.
  evaluators (never in any codec loss; different architecture AND seed):
           ridge : closed-form ridge regression voxel->CLIP (alpha chosen on a
                   10% train holdout).
           lin   : Linear->residual MLP->LN projector (LinearJudge family), seed+200.
  codecs   MLPCodec (same factorized-Laplace prior / uniform-noise quantizer /
           rate accounting as nzlab.Codec; MLP instead of 1D conv because voxel
           index has no stationary 1D structure for weight-shared convs).
           for each lambda_rate:
             base = fidelity E1 epochs -> branch (shared init)
             fid  = base + E2 epochs (MSE + rate)
             nz   = base + E2 epochs (MSE + rate + lam_task * (1-cos(J(x_hat), t)))
           pca   : classical transform coding (PCA keep-k + uniform quant + empirical
                   entropy), the fMRI analogue of the EEG DCT baseline.
  views    single (1200 test trials, the stored unit; bpp measured here),
           avg4 (3 x 4-rep means per image, compressed), avg12 (12-rep mean,
           compressed), avg12_dec (mean of 12 decoded single trials: what you get
           from the stored single-trial codes).
Results: grant/results/fmri/<subject>_s<seed>.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
PREP = ROOT / "data_fmri_full" / "prep"
RESULTS = ROOT / "grant" / "results" / "fmri"
CKPT = ROOT / "grant" / "ckpt" / "fmri"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True

LAMBDAS = [100.0, 30.0, 10.0, 3.0, 1.0, 0.3, 0.1]
PCA_GRID = [(16, 1.0), (32, 1.0), (64, 1.0), (64, 0.5), (128, 0.5), (256, 0.5), (512, 0.25)]


# --------------------------------------------------------------------------- #
# helpers copied from grant/nzlab.py (kept identical; nzlab is not imported so
# this workstream cannot perturb / be perturbed by the EEG sweeps)
# --------------------------------------------------------------------------- #
def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def seed_all(s):
    torch.manual_seed(s); np.random.seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def freeze(m):
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def save_json(obj, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)

    def conv(o):
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items() if not str(k).startswith("_")}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, float):
            return round(o, 5)
        return o
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(conv(obj), indent=1))
    tmp.replace(path)


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
CENTER = True     # set from --center in main()


def load(subject):
    z = np.load(PREP / f"{subject}.npz", allow_pickle=True)
    xtr = z["xtr"].astype(np.float32)                 # (Ntr, D)
    xte = z["xte"].astype(np.float32)                 # (Nte, R, D)
    mean = xtr.mean(0, keepdims=True)
    std = xtr.std(0, keepdims=True) + 1e-6
    xtr = (xtr - mean) / std
    xte = (xte - mean[None]) / std[None]
    ttr = torch.from_numpy(z["ttr"]).float()          # (Ntr, 512) target per trial
    gal = torch.from_numpy(z["gallery"]).float()      # (Nte, 512)
    # unique train targets (classes for the judge's InfoNCE)
    tkey = z["tr_key"]
    uniq, inv = np.unique(tkey, return_inverse=True)
    U = torch.zeros(len(uniq), ttr.shape[1])
    U[torch.from_numpy(inv)] = ttr
    if CENTER:
        # CLIP text prompts share a large common component (mean pairwise cos ~0.8);
        # maximizing raw cosine then rewards emitting that shared direction for every
        # trial (hubness collapse). Center on the mean of the unique TRAIN targets.
        m = F.normalize(U, dim=-1).mean(0, keepdim=True)
        ttr = F.normalize(ttr, dim=-1) - m
        U = F.normalize(U, dim=-1) - m
        gal = F.normalize(gal, dim=-1) - m
    Nte, R, D = xte.shape
    xte_t = torch.from_numpy(xte)
    g = R // 4
    perm = np.random.default_rng(0).permutation(R)[: g * 4]
    views = {
        "single": (xte_t.reshape(-1, D), torch.arange(Nte).repeat_interleave(R)),
        "avg4": (xte_t[:, perm].reshape(Nte, g, 4, D).mean(2).reshape(-1, D),
                 torch.arange(Nte).repeat_interleave(g)),
        "avg12": (xte_t.mean(1), torch.arange(Nte)),
    }
    return dict(subject=subject, D=D, R=R, Nte=Nte,
                x_train=torch.from_numpy(xtr).half().to(DEV),
                t=F.normalize(ttr, dim=-1).to(DEV),
                cls=torch.from_numpy(inv).long().to(DEV),
                U=F.normalize(U, dim=-1).to(DEV),
                gallery=F.normalize(gal, dim=-1),
                views=views, target_kind=str(z["target_kind"]),
                n_vox=D, n_train=xtr.shape[0], roi_info=str(z["roi_info"]))


def batches(n, batch, shuffle=True):
    idx = torch.randperm(n) if shuffle else torch.arange(n)
    for i in range(0, n, batch):
        yield idx[i:i + batch]


# --------------------------------------------------------------------------- #
# codec
# --------------------------------------------------------------------------- #
class MLPCodec(nn.Module):
    """Voxel-vector codec: MLP analysis/synthesis transforms around a c_lat-dim
    latent with the SAME factorized Laplace prior, additive-uniform-noise proxy
    and rounding as nzlab.Codec. bpp = modeled bits / number of voxel values."""

    def __init__(self, D, c_lat=256, hidden=1024, drop=0.1):
        super().__init__()
        self.D, self.c_lat = D, c_lat
        self.enc = nn.Sequential(
            nn.Dropout(drop), nn.Linear(D, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, c_lat))
        self.dec = nn.Sequential(
            nn.Linear(c_lat, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, D))
        self.log_b = nn.Parameter(torch.zeros(c_lat))

    def bits_map(self, y):
        b = F.softplus(self.log_b)[None, :].clamp_min(1e-4)

        def cdf(z):
            return 0.5 + 0.5 * torch.sign(z) * (1.0 - torch.exp(-z.abs() / b))
        p = (cdf(y + 0.5) - cdf(y - 0.5)).clamp_min(1e-9)
        return -torch.log2(p)

    def forward(self, x):
        y = self.enc(x)
        yq = y + (torch.rand_like(y) - 0.5) if self.training else torch.round(y)
        bpp = self.bits_map(yq).sum(1).mean() / self.D
        return self.dec(yq), bpp

    @torch.no_grad()
    def roundtrip(self, x):
        y = torch.round(self.enc(x))
        return self.dec(y), self.bits_map(y).sum(1) / self.D


class LinResCodec(MLPCodec):
    """Nonlinear transform coding with a linear core: y = A x + f(x), x_hat = S y + g(y),
    f/g small MLP residuals (zero-init output layers). A/S are initialized from the
    train PCA basis (A = V_k^T / (sd_k * step), S = V_k sd_k step), so the shared warm
    start begins at the PCA-k transform coder and training learns everything else.
    Same factorized Laplace prior / noise proxy / rounding / bpp as MLPCodec."""

    def __init__(self, D, c_lat=256, hidden=512, drop=0.1, pca=None, step=0.5):
        nn.Module.__init__(self)
        self.D, self.c_lat = D, c_lat
        self.enc_lin = nn.Linear(D, c_lat); self.dec_lin = nn.Linear(c_lat, D)
        hidden_ = max(hidden, 1)       # hidden == 0 -> linear transform codec (residuals unused)
        self.enc_res = nn.Sequential(nn.Dropout(drop), nn.Linear(D, hidden_), nn.GELU(),
                                     nn.Linear(hidden_, c_lat))
        self.dec_res = nn.Sequential(nn.Linear(c_lat, hidden_), nn.GELU(), nn.Linear(hidden_, D))
        for m in (self.enc_res[-1], self.dec_res[-1]):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        # Laplace scale for latents of std 1/step: b = std / sqrt(2)
        b0 = 1.0 / (step * math.sqrt(2))
        self.log_b = nn.Parameter(torch.full((c_lat,), math.log(math.expm1(b0))))
        if pca is not None:
            V, sd, mu = pca
            Vk, sk = V[:, :c_lat].float().cpu(), sd[:c_lat].float().cpu()
            mu = mu.float().cpu().reshape(-1)
            with torch.no_grad():
                self.enc_lin.weight.copy_((Vk / (sk * step)).t())
                self.enc_lin.bias.copy_(-(mu @ Vk) / (sk * step))
                self.dec_lin.weight.copy_(Vk * (sk * step))
                self.dec_lin.bias.copy_(mu)

        self.linear_only = hidden == 0

    def enc(self, x):
        return self.enc_lin(x) if self.linear_only else self.enc_lin(x) + self.enc_res(x)

    def dec(self, y):
        return self.dec_lin(y) if self.linear_only else self.dec_lin(y) + self.dec_res(y)


def train_codec(codec, d, lam_rate, judge=None, lam_task=0.0, epochs=40, batch=256,
                lr=1e-3, seed=0, wd=1e-4, parts="all", in_noise=0.0):
    """parts='dec': only synthesis transform (+prior) trained (encoder frozen).
    in_noise: Gaussian noise added to the codec INPUT (targets stay clean), an
    anti-memorization augmentation; applied identically to fid and nz branches."""
    seed_all(seed)
    codec = codec.to(DEV).train()
    if parts == "dec":
        params = [p for n, p in codec.named_parameters() if not n.startswith("enc")]
    else:
        params = list(codec.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    n = d["x_train"].shape[0]
    steps = epochs * math.ceil(n / batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    for _ in range(epochs):
        for b in batches(n, batch):
            b = b.to(DEV)
            x = d["x_train"][b].float()
            xh, bpp = codec(x + in_noise * torch.randn_like(x) if in_noise > 0 else x)
            loss = F.mse_loss(xh, x) + lam_rate * bpp
            if judge is not None and lam_task > 0:
                e = judge(xh, b) if isinstance(judge, CrossFitJudge) else judge(xh)
                loss = loss + lam_task * (1 - F.cosine_similarity(e, d["t"][b], dim=-1)).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step(); sched.step()
    return codec.eval()


@torch.no_grad()
def reconstruct(codec, x, batch=1200):
    xs, bs = [], []
    for i in range(0, x.shape[0], batch):
        xh, b = codec.roundtrip(x[i:i + batch].to(DEV).float())
        xs.append(xh.float().cpu()); bs.append(b.float().cpu())
    return torch.cat(xs), torch.cat(bs).numpy()


class PCACodec:
    """Classical transform coding: PCA basis (fit on train), keep k components,
    uniform scalar quantization at step*std_k, rate = empirical entropy per kept
    coefficient over the test single trials (adaptive arithmetic coder bound)."""

    def __init__(self, V, mu, sd, k, step):
        self.V, self.mu, self.sd, self.k, self.step = V[:, :k], mu, sd[:k], k, step

    @torch.no_grad()
    def roundtrip(self, x):
        x = x.to(DEV).float()
        c = (x - self.mu) @ self.V / self.sd
        q = torch.round(c / self.step)
        return (q * self.step * self.sd) @ self.V.t() + self.mu, q

    def rate_bpp(self, x):
        q = self.roundtrip(x)[1].to(torch.int64).cpu().numpy()
        bits = 0.0
        for j in range(q.shape[1]):
            _, cnt = np.unique(q[:, j], return_counts=True)
            p = cnt / q.shape[0]
            bits += -(p * np.log2(p)).sum()
        return bits / x.shape[1]


# --------------------------------------------------------------------------- #
# judges / evaluators
# --------------------------------------------------------------------------- #
class MLPJudge(nn.Module):
    def __init__(self, D, hidden=1024, out=512, drop=0.5, in_drop=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(in_drop), nn.Linear(D, hidden), nn.LayerNorm(hidden),
                                 nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, out))

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


class LinJudge(nn.Module):
    """LinearJudge family (Linear -> residual GELU MLP -> LN)."""

    def __init__(self, D, out=512, drop=0.3):
        super().__init__()
        self.lin = nn.Linear(D, out)
        self.res = nn.Sequential(nn.GELU(), nn.Linear(out, out), nn.Dropout(drop))
        self.ln = nn.LayerNorm(out)

    def forward(self, x):
        h = self.lin(x)
        return F.normalize(self.ln(h + self.res(h)), dim=-1)


def train_judge(model, d, epochs=60, batch=256, lr=3e-4, wd=1e-2, seed=0, temp=0.05, noise=0.0,
                idx=None):
    """InfoNCE vs the full unique-train-target gallery (with 12 images/concept and
    text targets, duplicate positives in a batch would otherwise be negatives)."""
    seed_all(seed)
    model = model.to(DEV).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    idx = torch.arange(d["x_train"].shape[0], device=DEV) if idx is None else idx.to(DEV)
    n = idx.numel()
    steps = epochs * math.ceil(n / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    for _ in range(epochs):
        for b in batches(n, batch):
            b = idx[b.to(DEV)]
            x = d["x_train"][b].float()
            if noise > 0:          # input-noise augmentation (robustness of the frozen judge)
                x = x + noise * torch.randn_like(x)
            logits = model(x) @ d["U"].t() / temp
            loss = F.cross_entropy(logits, d["cls"][b])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
    return freeze(model)


class CrossFitJudge(nn.Module):
    """K judges, judge k trained on all train trials EXCEPT fold k. In the codec's
    task loss, trial i is scored by the judge that never saw trial i (so the task
    gradient cannot reward the judge's memorized train-trial idiosyncrasies).
    forward(x) without indices (evaluation) = normalized mean of the K embeddings."""

    def __init__(self, judges, fold):
        super().__init__()
        self.js = nn.ModuleList(judges); self.register_buffer("fold", fold)

    def forward(self, x, idx=None):
        if idx is None:
            return F.normalize(torch.stack([j(x) for j in self.js]).mean(0), dim=-1)
        f = self.fold[idx]
        out = torch.zeros(x.shape[0], self.js[0].net[-1].out_features, device=x.device, dtype=x.dtype)
        for k, j in enumerate(self.js):
            m = f == k
            if m.any():
                out = out.index_put((m.nonzero()[:, 0],), j(x[m]))
        return out


class Ridge(nn.Module):
    def __init__(self, W, mu):
        super().__init__()
        self.register_buffer("W", W); self.register_buffer("mu", mu)

    def forward(self, x):
        return F.normalize((x - self.mu) @ self.W, dim=-1)


def fit_ridge(d, seed=0, alphas=(1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5)):
    """Dual-form ridge voxel->CLIP; alpha picked by top-5 retrieval on a 10% split
    of train classes (whole classes held out, so it measures generalization)."""
    X = d["x_train"].float(); Y = d["t"]
    g = torch.Generator().manual_seed(seed + 400)
    ncls = int(d["cls"].max()) + 1
    hold_cls = torch.randperm(ncls, generator=g)[: max(10, ncls // 10)].sort().values.to(DEV)
    is_h = torch.isin(d["cls"], hold_cls)

    def solve(Xa, Ya, a):
        mu = Xa.mean(0, keepdim=True); Xc = Xa - mu
        K = Xc @ Xc.t()
        A = torch.linalg.solve(K + a * torch.eye(K.shape[0], device=DEV), Ya)
        return Xc.t() @ A, mu

    best = None
    for a in alphas:
        W, mu = solve(X[~is_h], Y[~is_h], a)
        e = F.normalize((X[is_h] - mu) @ W, dim=-1)
        lab = torch.searchsorted(hold_cls, d["cls"][is_h])
        sims = e @ d["U"][hold_cls].t()
        top5 = (sims.topk(5, -1).indices == lab[:, None]).any(1).float().mean().item()
        if best is None or top5 > best[1]:
            best = (a, top5)
    W, mu = solve(X, Y, best[0])
    return Ridge(W, mu).eval(), best


@torch.no_grad()
def embed(model, x, batch=1200):
    return torch.cat([model(x[i:i + batch].to(DEV).float()).float().cpu()
                      for i in range(0, x.shape[0], batch)])


def retrieval(emb, row, gal):
    sims = F.normalize(emb, dim=-1) @ gal.t()
    rk = sims.topk(5, -1).indices
    return {"top1": (rk[:, 0] == row).float().mean().item(),
            "top5": (rk == row[:, None]).any(1).float().mean().item()}


def evaluate(xh_views, d, judges, x_views=None):
    out = {}
    for v, xh in xh_views.items():
        row = d["views"]["avg12" if v == "avg12_dec" else v][1]
        r = {}
        if x_views is not None:
            ref = x_views["avg12" if v == "avg12_dec" else v]
            r["mse"] = F.mse_loss(xh, ref).item()
            r["var_explained"] = 1 - r["mse"] / ref.var().item()
        for jn, j in judges.items():
            r[jn] = retrieval(embed(j, xh), row, d["gallery"])
        out[v] = r
    return out


# --------------------------------------------------------------------------- #
def run(subject, seed, args):
    out = RESULTS / f"{subject}_s{seed}.json"
    if out.exists() and not args.force:
        log(f"[{subject} s{seed}] exists, skip"); return
    t0 = time.time()
    d = load(subject)
    D, R, Nte = d["D"], d["R"], d["Nte"]
    log(f"[{subject} s{seed}] D={D} train={d['n_train']} test={Nte}x{R} targets={d['target_kind']}")
    res = {"subject": subject, "seed": seed, "n_vox": D, "n_train": d["n_train"],
           "n_test": Nte, "reps": R, "target_kind": d["target_kind"], "roi_info": d["roi_info"],
           "config": {k: v for k, v in vars(args).items() if k not in ("subjects", "seeds")}
           | {"lambdas": LAMBDAS}}

    judges = {"mlp": train_judge(MLPJudge(D), d, args.judge_epochs, seed=seed, noise=args.judge_noise)}
    task_judge = judges["mlp"]
    if args.crossfit > 1:
        n = d["x_train"].shape[0]
        fold = (torch.randperm(n, generator=torch.Generator().manual_seed(seed + 500)) % args.crossfit).to(DEV)
        cf = [train_judge(MLPJudge(D), d, args.judge_epochs, seed=seed + 10 + k, noise=args.judge_noise,
                          idx=(fold != k).nonzero()[:, 0]) for k in range(args.crossfit)]
        judges["mlp_cf"] = task_judge = freeze(CrossFitJudge(cf, fold))
    judges["lin"] = train_judge(LinJudge(D), d, args.judge_epochs, lr=1e-4, wd=1e-2, seed=seed + 200)
    judges["ridge"], (alpha, hv) = fit_ridge(d, seed)
    res["ridge_alpha"] = alpha; res["ridge_holdout_top5"] = hv
    log(f"[{subject} s{seed}] judges trained ({time.time()-t0:.0f}s), ridge alpha={alpha:g}")

    xv = {v: x for v, (x, _) in d["views"].items()}

    def score(codec_fn):
        xh = {}; bpp = None
        for v, x in xv.items():
            xh[v], b = codec_fn(x)
            if v == "single":
                bpp = float(np.mean(b))
        xh["avg12_dec"] = xh["single"].reshape(Nte, R, D).mean(1)
        r = evaluate(xh, d, judges, xv | {"avg12_dec": xv["avg12"]})
        r["bpp"] = bpp; r["ratio_fp16"] = 16.0 / max(bpp, 1e-9)
        return r

    res["raw"] = evaluate(xv | {"avg12_dec": xv["avg12"]}, d, judges)
    log(f"[{subject} s{seed}] raw top5 single " +
        " ".join(f"{j}={res['raw']['single'][j]['top5']:.3f}" for j in judges) +
        " | avg12 " + " ".join(f"{j}={res['raw']['avg12'][j]['top5']:.3f}" for j in judges))
    save_json(res, out)

    # ---- PCA transform-coding baseline ---------------------------------- #
    # randomized SVD on CPU (only <=512 components needed; keeps GPU footprint small)
    X = d["x_train"].float().cpu()
    mu = X.mean(0, keepdim=True)
    torch.manual_seed(seed)
    _, S_, V = torch.svd_lowrank(X - mu, q=max(k for k, _ in PCA_GRID) + 32, niter=4)
    sd = (S_ / math.sqrt(X.shape[0] - 1)).to(DEV)
    V, mu = V.contiguous().to(DEV), mu.to(DEV)
    res["pca"] = {}
    for k, step in PCA_GRID:
        pc = PCACodec(V, mu, sd, k, step)
        r = score(lambda x, pc=pc: (pc.roundtrip(x)[0].cpu(), np.zeros(1)))
        r["bpp"] = pc.rate_bpp(xv["single"]); r["ratio_fp16"] = 16.0 / max(r["bpp"], 1e-9)
        res["pca"][f"{k}_{step}"] = r
        log(f"[{subject} s{seed}] pca k={k} step={step} bpp={r['bpp']:.4f} mse1={r['single']['mse']:.3f} "
            f"mlp1={r['single']['mlp']['top5']:.3f} ridge1={r['single']['ridge']['top5']:.3f}")
    pca_init = (V, sd, mu)
    del X

    def make_codec():
        if args.arch == "mlp":
            return MLPCodec(D, args.c_lat, args.hidden)
        return LinResCodec(D, args.c_lat, args.hidden, pca=pca_init if args.pca_init else None)

    # ---- learned codecs ------------------------------------------------- #
    res["codecs"] = {}
    ck = CKPT / f"{subject}_s{seed}"; ck.mkdir(parents=True, exist_ok=True)
    for lam in LAMBDAS:
        seed_all(seed)
        base = train_codec(make_codec(), d, lam, epochs=args.e1, seed=seed)
        state = {k: v.clone() for k, v in base.state_dict().items()}
        fid = train_codec(base, d, lam, epochs=args.e2, seed=seed + 1, lr=args.lr2,
                          parts=args.parts, in_noise=args.in_noise)
        nz = make_codec().to(DEV); nz.load_state_dict(state)
        nz = train_codec(nz, d, lam, task_judge, args.lam_task, epochs=args.e2, seed=seed + 1, lr=args.lr2,
                         parts=args.parts, in_noise=args.in_noise)
        ent = {}
        for name, m in (("fid", fid), ("nz", nz)):
            ent[name] = score(lambda x, m=m: reconstruct(m, x))
            if args.save_ckpt:
                torch.save(m.state_dict(), ck / f"{name}_{lam}.pt")
        res["codecs"][str(lam)] = ent
        f, z = ent["fid"], ent["nz"]
        log(f"[{subject} s{seed}] lam={lam}: bpp {f['bpp']:.4f}/{z['bpp']:.4f} | mse1 "
            f"{f['single']['mse']:.3f}/{z['single']['mse']:.3f} | single top5 mlp "
            f"{f['single']['mlp']['top5']:.3f}/{z['single']['mlp']['top5']:.3f} ridge "
            f"{f['single']['ridge']['top5']:.3f}/{z['single']['ridge']['top5']:.3f} lin "
            f"{f['single']['lin']['top5']:.3f}/{z['single']['lin']['top5']:.3f} | avg12_dec ridge "
            f"{f['avg12_dec']['ridge']['top5']:.3f}/{z['avg12_dec']['ridge']['top5']:.3f}")
        save_json(res, out)
        del base, fid, nz
    res["secs"] = time.time() - t0
    save_json(res, out)
    log(f"[{subject} s{seed}] done in {res['secs']:.0f}s")
    del d; torch.cuda.empty_cache()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--subjects", nargs="+", default=["sub-01", "sub-02", "sub-03"])
    a.add_argument("--seeds", nargs="+", type=int, default=[0])
    a.add_argument("--e1", type=int, default=150)
    a.add_argument("--e2", type=int, default=5)
    a.add_argument("--lr2", type=float, default=2e-4)
    a.add_argument("--lam_task", type=float, default=0.3)
    a.add_argument("--judge_epochs", type=int, default=60)
    a.add_argument("--c_lat", type=int, default=256)
    a.add_argument("--hidden", type=int, default=0)
    a.add_argument("--mem_frac", type=float, default=0.28)
    a.add_argument("--arch", default="linres", choices=["linres", "mlp"])
    a.add_argument("--pca_init", type=int, default=1)
    a.add_argument("--judge_noise", type=float, default=1.0)
    a.add_argument("--parts", default="all", choices=["all", "dec"])
    a.add_argument("--in_noise", type=float, default=0.0)
    a.add_argument("--center", type=int, default=1, help="center CLIP targets on train-concept mean")
    a.add_argument("--crossfit", type=int, default=0, help="K>1: out-of-fold task judges")
    a.add_argument("--min_free_gb", type=float, default=1.5)
    a.add_argument("--save_ckpt", action="store_true")
    a.add_argument("--force", action="store_true")
    a.add_argument("--out", default=None, help="results dir override (calibration runs)")
    a.add_argument("--lambdas", nargs="+", type=float, default=None)
    args = a.parse_args()
    global RESULTS, LAMBDAS, CENTER
    CENTER = bool(args.center)
    if args.out:
        RESULTS = Path(args.out)
    if args.lambdas:
        LAMBDAS = args.lambdas
    if DEV == "cuda":
        # the GPU is shared with other workstreams: wait for headroom, then cap ourselves
        while torch.cuda.mem_get_info()[0] < args.min_free_gb * 2**30:
            log(f"waiting for GPU memory (free {torch.cuda.mem_get_info()[0]/2**30:.2f} GB)")
            time.sleep(60)
        torch.cuda.set_per_process_memory_fraction(args.mem_frac)
    for seed in args.seeds:
        for s in args.subjects:
            run(s, seed, args)


if __name__ == "__main__":
    main()
