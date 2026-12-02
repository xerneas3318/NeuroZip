"""NeuroZip grant lab: shared library for the grant-workstream experiments.

Everything the WS1-WS4 experiment scripts share lives here so that every
comparison uses *exactly* the same data views, judges, training loops and
metrics. Design rules:

* One modality-agnostic codec family (`Codec`) parameterized by channel count
  and epoch length. For THINGS-EEG (63 ch x 250 samples) the default config is
  layer-for-layer identical to the shipped `codec.EEGCodec` (conv-only v4).
* Judges are frozen after training. The task loss backprops THROUGH the
  frozen judge into the codec decoder (requires_grad False on judge params,
  no torch.no_grad around the forward).
* Independent evaluators (different architecture, different seed, never in
  any codec's loss) are what the non-circular claims rest on.
* Rate is the modeled factorized-prior rate on the *stored* unit (single
  trials), reported as bits per sample (bpp) and ratio vs fp16 (16 / bpp).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
EEG_DIR = ROOT / "data" / "Preprocessed_data_250Hz_whiten"
MEG_DIR = ROOT / "data_meg" / "Preprocessed_data"
CKPT = ROOT / "grant" / "ckpt"
RESULTS = ROOT / "grant" / "results"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def seed_all(s):
    torch.manual_seed(s)
    np.random.seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def batches(n, batch, shuffle, gen=None, device="cpu"):
    idx = torch.randperm(n, generator=gen) if shuffle else torch.arange(n)
    for i in range(0, n, batch):
        yield idx[i:i + batch]


# =========================================================================== #
# Data
# =========================================================================== #

def _clip_feats(split):
    return torch.load(EEG_DIR / f"ViT-B-32_features_{split}.pt", weights_only=False,
                      map_location="cpu")


def _concept_order(texts_nr):
    """Unique concepts in row order of an (N, R) text array."""
    return [str(t) for t in texts_nr[:, 0]]


import os
DATA_ON_CPU = os.environ.get("NZ_DATA_ON_CPU", "0") == "1"


def getx(d, sel):
    """Fetch training epochs `sel` as float32 on DEV, wherever x_train lives."""
    xt = d["x_train"]
    if xt.device.type == "cpu":
        return xt[sel.cpu()].to(DEV, non_blocking=True).float()
    return xt[sel.to(xt.device)].float()


def load_dataset(subject, modality="eeg", device=None, holdout=True, extra_views=True):
    device = device or ("cpu" if DATA_ON_CPU else DEV)
    """Return a dict with GPU-resident fp16 train set + test views + galleries.

    keys:
      x_train (N*R, C, T) fp16 on device, normalized per channel (train stats)
      t_img   (N*R, 512) CLIP image feature of each train epoch
      t_txt   (N*R, 512) CLIP text feature of each train epoch's concept
      y_train (N*R,) train concept index (0..n_train_concepts-1)
      views   {name: (x (Q,C,T) float cpu, row (Q,) test concept idx)}
      img_gallery (200,512), txt_gallery (200,512)
      holdout_train (200, 60, C, T) raw test reps for the independent classifier
      holdout_views {name: (x, row)} on the 20 reps that classifier never sees
    """
    root = EEG_DIR if modality == "eeg" else MEG_DIR
    while not ((root / subject / "train.pt").exists() and (root / subject / "test.pt").exists()):
        time.sleep(30)                      # wait for the background download
    tr = torch.load(root / subject / "train.pt", weights_only=False, map_location="cpu")
    te = torch.load(root / subject / "test.pt", weights_only=False, map_location="cpu")
    if modality == "eeg":
        fe_tr, fe_te = _clip_feats("train"), _clip_feats("test")
    else:
        fe_tr = torch.load(root.parent / "ViT-B-32_features_train.pt", weights_only=False)
        fe_te = torch.load(root.parent / "ViT-B-32_features_test.pt", weights_only=False)

    xtr = np.asarray(tr["eeg"] if "eeg" in tr else tr["meg"])
    xte = np.asarray(te["eeg"] if "eeg" in te else te["meg"])
    if xtr.ndim == 3:
        xtr = xtr[:, None]
    if xte.ndim == 3:
        xte = xte[:, None]
    Ntr, Rtr, C, T = xtr.shape
    Nte, Rte = xte.shape[:2]

    def _paths(dd, N, R):
        a = np.asarray(dd["img"], dtype=object)
        if a.ndim == 1:
            a = np.repeat(a[:, None], R, axis=1) if len(a) == N else a.reshape(N, R)
        return a.astype(str)

    def _texts(dd, paths):
        if "text" in dd:
            return np.asarray(dd["text"]).astype(str).reshape(paths.shape)
        return np.vectorize(lambda p: p.split("/")[-2].split("_", 1)[1])(paths)

    img_tr2 = _paths(tr, Ntr, Rtr)
    txt_tr2 = _texts(tr, img_tr2)
    te_img = _paths(te, Nte, Rte)
    te_txt = _texts(te, te_img)
    keep = np.array([str(p) in fe_tr["img_features"] for p in img_tr2[:, 0]])
    if not keep.all():
        print(f"[data] {subject}: dropping {(~keep).sum()} train images without CLIP features")
        xtr, img_tr2, txt_tr2 = xtr[keep], img_tr2[keep], txt_tr2[keep]
        Ntr = xtr.shape[0]
    # per-channel stats on train (float64 accumulate, chunked for RAM)
    s1 = np.zeros(C); s2 = np.zeros(C); cnt = 0
    for i in range(0, Ntr, 2000):
        blk = xtr[i:i + 2000].astype(np.float64)
        s1 += blk.sum(axis=(0, 1, 3)); s2 += (blk ** 2).sum(axis=(0, 1, 3))
        cnt += blk.shape[0] * blk.shape[1] * blk.shape[3]
    mean = s1 / cnt
    std = np.sqrt(np.maximum(s2 / cnt - mean ** 2, 1e-12))
    m_t = torch.tensor(mean, dtype=torch.float32)[None, :, None]
    s_t = torch.tensor(std, dtype=torch.float32)[None, :, None]

    x_train = torch.empty((Ntr * Rtr, C, T), dtype=torch.float16, device=device)
    flat = xtr.reshape(Ntr * Rtr, C, T)
    for i in range(0, flat.shape[0], 8000):
        blk = (torch.from_numpy(flat[i:i + 8000].astype(np.float32)) - m_t) / s_t
        x_train[i:i + 8000] = blk.half().to(device)
    if x_train.device.type == "cpu" and torch.cuda.is_available():
        x_train = x_train.pin_memory()
    xte_n = ((torch.from_numpy(xte.astype(np.float32)) - m_t[None]) / s_t[None])  # (N,R,C,T)

    img_tr = img_tr2.reshape(-1)
    txt_tr = txt_tr2.reshape(-1)
    t_img = torch.stack([fe_tr["img_features"][str(p)].float() for p in img_tr])
    tf = fe_tr["text_features"]
    t_txt = torch.stack([tf[str(c)].float() for c in txt_tr])
    tr_concepts = sorted(set(str(c) for c in txt_tr))
    cidx = {c: i for i, c in enumerate(tr_concepts)}
    y_train = torch.tensor([cidx[str(c)] for c in txt_tr]).long()

    img_gallery = torch.stack([fe_te["img_features"][str(p)].float() for p in te_img[:, 0]])
    txt_gallery = torch.stack([fe_te["text_features"][str(c)].float() for c in te_txt[:, 0]])

    views = {"avg80": (xte_n.mean(1), torch.arange(Nte))}
    if extra_views:
        g = Rte // 4
        perm = np.random.default_rng(0).permutation(Rte)[: g * 4]
        avg4_perm = perm
        views["avg4"] = (xte_n[:, perm].reshape(Nte, g, 4, C, T).mean(2).reshape(-1, C, T),  # noqa
                         torch.arange(Nte).repeat_interleave(g))
    views["single"] = (xte_n.reshape(-1, C, T), torch.arange(Nte).repeat_interleave(Rte))

    d = dict(subject=subject, modality=modality, C=C, T=T,
             x_train=x_train, t_img=t_img.to(DEV), t_txt=t_txt.to(DEV),
             y_train=y_train.to(DEV), n_train_concepts=len(tr_concepts),
             views=views, img_gallery=img_gallery, txt_gallery=txt_gallery,
             norm=(m_t, s_t), n_test=Nte, r_test=Rte,
             avg4_perm=avg4_perm if extra_views else None)
    if holdout:
        perm = np.random.default_rng(0).permutation(Rte)
        n_tr = int(round(Rte * 0.75))
        hold_tr = xte_n[:, perm[:n_tr]]
        va = xte_n[:, perm[n_tr:]]
        d["holdout_train"] = hold_tr
        d["holdout_views"] = {
            "single_unseen": (va.reshape(-1, C, T), torch.arange(Nte).repeat_interleave(va.shape[1])),
            "avg_unseen": (va.mean(1), torch.arange(Nte)),
        }
    del tr, te, xtr, xte, flat
    return d


# =========================================================================== #
# Codecs
# =========================================================================== #

class ConvNormAct(nn.Module):
    """Identical to codec.ConvNormAct (so EEG configs reproduce EEGCodec)."""

    def __init__(self, c_in, c_out, k=5, stride=1, transpose=False, causal=False):
        super().__init__()
        self.causal, self.transpose, self.k, self.stride = causal, transpose, k, stride
        if transpose:
            if causal:
                # causal x2 upsample: repeat-nearest then left-padded conv
                self.conv = nn.Conv1d(c_in, c_out, 3, padding=0)
            else:
                self.conv = nn.ConvTranspose1d(c_in, c_out, kernel_size=k, stride=stride,
                                               padding=1, output_padding=0)
        else:
            self.conv = nn.Conv1d(c_in, c_out, k, stride=stride,
                                  padding=0 if causal else k // 2)
        self.norm = nn.GroupNorm(min(8, c_out), c_out)
        self.act = nn.GELU()

    def forward(self, x):
        if self.causal:
            if self.transpose:
                x = x.repeat_interleave(2, dim=-1)
                x = F.pad(x, (2, 0))
            else:
                # left pad so output[t] depends on inputs <= its block end
                x = F.pad(x, (self.k - self.stride, 0))
        return self.act(self.norm(self.conv(x)))


class Codec(nn.Module):
    """Modality-agnostic 1D conv codec, x8 temporal downsampling.

    c_lat latent channels x ceil(T/8) latent steps. Factorized Laplace prior.
    `causal=True` -> every conv is left-padded and upsampling is nearest+conv,
    so decoding latent step k needs only input samples < 8(k+1): a streaming
    codec with one-frame (8 samples) algorithmic latency.
    `progressive=True` -> nested-dropout training over latent channels: the
    first k channels form a decodable prefix for k in `prefixes`.

    NOTE on GroupNorm: GroupNorm normalizes over the full time axis, which leaks
    future context. For the causal variant we therefore use a per-timestep
    channel LayerNorm-style group norm (GroupNorm applied pointwise is not
    available, so we swap to nn.GroupNorm(1, C) on (B*T, C, 1)). See CausalNorm.
    """

    def __init__(self, n_ch=63, n_t=250, c_lat=32, hidden=128, causal=False,
                 progressive=False, prefixes=(4, 8, 16, 32)):
        super().__init__()
        self.n_ch, self.n_t, self.c_lat, self.hidden = n_ch, n_t, c_lat, hidden
        self.causal, self.progressive = causal, progressive
        self.prefixes = [p for p in prefixes if p <= c_lat]
        self.t_pad = int(math.ceil(n_t / 8) * 8)
        self.pad_l = (self.t_pad - n_t) // 2 if not causal else self.t_pad - n_t
        self.pad_r = (self.t_pad - n_t) - self.pad_l if not causal else 0
        self.t_lat = self.t_pad // 8
        h = hidden
        if causal:
            self.stem_conv = nn.Conv1d(n_ch, h, 15)
        else:
            self.stem_conv = nn.Conv1d(n_ch, h, kernel_size=15, padding=7)
        self.stem_norm = nn.GroupNorm(8, h)
        self.enc = nn.Sequential(
            ConvNormAct(h, h, 5, 2, causal=causal),
            ConvNormAct(h, 2 * h, 5, 2, causal=causal),
            ConvNormAct(2 * h, 2 * h, 3, 2, causal=causal),
        )
        self.to_latent = nn.Conv1d(2 * h, c_lat, 1)
        self.from_latent = nn.Conv1d(c_lat, 2 * h, 1)
        self.dec = nn.Sequential(
            ConvNormAct(2 * h, 2 * h, 4, 2, transpose=True, causal=causal),
            ConvNormAct(2 * h, h, 4, 2, transpose=True, causal=causal),
            ConvNormAct(h, h, 4, 2, transpose=True, causal=causal),
        )
        if causal:
            self.head1 = nn.Conv1d(h, h, 7)
        else:
            self.head1 = nn.Conv1d(h, h, kernel_size=7, padding=3)
        self.head2 = nn.Conv1d(h, n_ch, 1)
        self.log_b = nn.Parameter(torch.zeros(c_lat))
        if causal:
            # replace every GroupNorm with a per-timestep norm (no future leak)
            for m in self.modules():
                if isinstance(m, ConvNormAct):
                    m.norm = CausalNorm(m.norm.num_channels)
            self.stem_norm = CausalNorm(h)

    # -- encoder / decoder --------------------------------------------------- #
    def encode(self, x):
        if self.causal:
            x = F.pad(x, (self.pad_l, 0))
            x = F.pad(x, (14, 0))
        else:
            x = F.pad(x, (self.pad_l, self.pad_r), mode="reflect")
        x = F.gelu(self.stem_norm(self.stem_conv(x)))
        return self.to_latent(self.enc(x))

    def decode(self, z):
        x = self.dec(self.from_latent(z))
        if self.causal:
            x = F.pad(x, (6, 0))
        x = self.head2(F.gelu(self.head1(x)))
        if self.causal:
            return x[..., self.pad_l:]
        return x[..., self.pad_l:self.t_pad - self.pad_r]

    def bits(self, y):
        """Mean bits per latent symbol under the factorized Laplace prior."""
        return self.bits_map(y).mean()

    def bits_map(self, y):
        b = F.softplus(self.log_b)[None, :, None].clamp_min(1e-4)

        def cdf(z):
            return 0.5 + 0.5 * torch.sign(z) * (1.0 - torch.exp(-z.abs() / b))
        p = (cdf(y + 0.5) - cdf(y - 0.5)).clamp_min(1e-9)
        return -torch.log2(p)

    def bpp_factor(self, k=None):
        k = self.c_lat if k is None else k
        return k * self.t_lat / (self.n_ch * self.n_t)

    def forward(self, x, k=None):
        """Training forward. Returns (x_hat, bpp). k = prefix length (progressive)."""
        y = self.encode(x)
        yq = y + (torch.rand_like(y) - 0.5) if self.training else torch.round(y)
        if k is not None and k < self.c_lat:
            bm = self.bits_map(yq)[:, :k]
            yq = torch.cat([yq[:, :k], torch.zeros_like(yq[:, k:])], 1)
            bpp = bm.mean() * self.bpp_factor(k)
        else:
            bpp = self.bits(yq) * self.bpp_factor()
        return self.decode(yq), bpp

    @torch.no_grad()
    def roundtrip(self, x, k=None):
        y = torch.round(self.encode(x))
        if k is not None and k < self.c_lat:
            bm = self.bits_map(y)[:, :k]
            y = torch.cat([y[:, :k], torch.zeros_like(y[:, k:])], 1)
            bits = bm.flatten(1).sum(1)
        else:
            bits = self.bits_map(y).flatten(1).sum(1)
        return self.decode(y), bits / (self.n_ch * self.n_t)   # per-epoch bpp


class CausalNorm(nn.Module):
    """Normalize over channels at each timestep (no temporal statistics)."""

    def __init__(self, c):
        super().__init__()
        self.ln = nn.LayerNorm(c)

    def forward(self, x):
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class RVQCodec(nn.Module):
    """Residual-VQ (RQ-VAE style) bottleneck on the same encoder/decoder.

    Depth-D residual quantization with K-entry codebooks over c_lat-dim latent
    vectors at each of t_lat steps. Rate = D * t_lat * log2(K) bits (fixed),
    progressive by construction: decoding the first d < D stages is a valid
    lower-rate reconstruction. EMA codebooks + commitment loss + dead-code reset.
    """

    def __init__(self, n_ch=63, n_t=250, c_lat=32, hidden=128, depth=8, K=256,
                 decay=0.99):
        super().__init__()
        self.base = Codec(n_ch, n_t, c_lat, hidden)
        self.depth, self.K, self.decay, self.c_lat = depth, K, decay, c_lat
        self.register_buffer("codebooks", torch.randn(depth, K, c_lat) * 0.1)
        self.register_buffer("ema_n", torch.ones(depth, K))
        self.register_buffer("ema_w", self.codebooks.clone())
        self.register_buffer("inited", torch.zeros(depth))
        self.n_ch, self.n_t, self.t_lat = n_ch, n_t, self.base.t_lat

    def bpp(self, d=None):
        d = self.depth if d is None else d
        return d * self.t_lat * math.log2(self.K) / (self.n_ch * self.n_t)

    @torch.no_grad()
    def indices(self, x, d_use=None):
        """Integer code indices (B, depth_used, T_lat) for entropy / usage stats."""
        z = self.base.encode(x)
        B, Cl, Tl = z.shape
        r = z.transpose(1, 2).reshape(-1, Cl)
        out = []
        for d in range(self.depth if d_use is None else d_use):
            cb = self.codebooks[d]
            idx = ((r ** 2).sum(1, keepdim=True) - 2 * r @ cb.t() + (cb ** 2).sum(1)[None]).argmin(1)
            out.append(idx.reshape(B, Tl))
            r = r - cb[idx]
        return torch.stack(out, 1)

    def quantize(self, z, d_use=None, train=False):
        B, Cl, Tl = z.shape
        r = z.transpose(1, 2).reshape(-1, Cl)
        out = torch.zeros_like(r)
        d_use = self.depth if d_use is None else d_use
        commit = 0.0
        for d in range(d_use):
            cb = self.codebooks[d]
            if train and self.inited[d] == 0:
                sel = torch.randperm(r.shape[0], device=r.device)[: self.K]
                self.codebooks[d].copy_(r[sel].detach()); self.ema_w[d].copy_(r[sel].detach())
                self.inited[d] = 1
                cb = self.codebooks[d]
            dist = (r.detach() ** 2).sum(1, keepdim=True) - 2 * r.detach() @ cb.t() + (cb ** 2).sum(1)[None]
            idx = dist.argmin(1)
            q = cb[idx]
            if train:
                with torch.no_grad():
                    oh = F.one_hot(idx, self.K).float()
                    n = oh.sum(0)
                    self.ema_n[d].mul_(self.decay).add_(n, alpha=1 - self.decay)
                    self.ema_w[d].mul_(self.decay).add_(oh.t() @ r.detach(), alpha=1 - self.decay)
                    nn_ = (self.ema_n[d] + 1e-5) / (self.ema_n[d].sum() + self.K * 1e-5) * self.ema_n[d].sum()
                    self.codebooks[d].copy_(self.ema_w[d] / nn_[:, None])
                    dead = self.ema_n[d] < 1e-2
                    if dead.any():
                        sel = torch.randint(0, r.shape[0], (int(dead.sum()),), device=r.device)
                        self.codebooks[d][dead] = r.detach()[sel]
                        self.ema_w[d][dead] = r.detach()[sel]
                        self.ema_n[d][dead] = 1.0
                commit = commit + F.mse_loss(r, q.detach())
            out = out + q
            r = r - q.detach() if not train else r - q
        zq = out.reshape(B, Tl, Cl).transpose(1, 2)
        zq_st = z + (zq - z).detach()
        return zq_st, commit

    def forward(self, x, d_use=None):
        z = self.base.encode(x)
        zq, commit = self.quantize(z, d_use, train=self.training)
        return self.base.decode(zq), commit

    @torch.no_grad()
    def roundtrip(self, x, d_use=None):
        z = self.base.encode(x)
        zq, _ = self.quantize(z, d_use, train=False)
        bpp = torch.full((x.shape[0],), self.bpp(d_use), device=x.device)
        return self.base.decode(zq), bpp


class DCTCodec:
    """Classical transform-coding baseline (JPEG-style, no learning).

    Per channel: DCT-II along time, keep the lowest `keep` coefficients,
    uniform scalar quantization with step `step` (coefficients are scaled by
    a per-coefficient std fit on train so one step size spans all bands),
    rate = empirical entropy of the quantized symbols per coefficient index
    (an adaptive arithmetic coder achieves this within a fraction of a percent).
    """

    def __init__(self, n_t, keep, step, coef_std):
        self.n_t, self.keep, self.step = n_t, keep, step
        n = torch.arange(n_t).float()
        k = torch.arange(n_t).float()
        M = torch.cos(math.pi / n_t * (n[None, :] + 0.5) * k[:, None])
        M[0] *= 1 / math.sqrt(2)
        self.M = (M * math.sqrt(2 / n_t)).to(DEV)          # orthonormal DCT-II
        self.coef_std = coef_std.to(DEV)                    # (C, keep)

    @staticmethod
    def fit_std(x_train, n_t, keep, n=8000):
        M = DCTCodec(n_t, keep, 1.0, torch.ones(1, keep)).M
        idx = torch.randperm(x_train.shape[0])[:n]
        c = x_train[idx.to(x_train.device)].to(DEV).float() @ M.t()
        return c[..., :keep].std(0).clamp_min(1e-4).cpu()

    @torch.no_grad()
    def roundtrip(self, x):
        c = (x @ self.M.t())[..., : self.keep] / self.coef_std
        q = torch.round(c / self.step)
        chat = torch.zeros(*x.shape[:-1], self.n_t, device=x.device)
        chat[..., : self.keep] = q * self.step * self.coef_std
        return chat @ self.M, q

    @torch.no_grad()
    def rate_bpp(self, x_eval, batch=2000):
        """Empirical entropy per (channel, coefficient) position, in bits per sample."""
        qs = []
        for i in range(0, x_eval.shape[0], batch):
            qs.append(self.roundtrip(x_eval[i:i + batch].to(DEV))[1].to(torch.int32).cpu())
        q = torch.cat(qs)                       # (Q, C, keep)
        Q, C, Kp = q.shape
        q = q.reshape(Q, -1).numpy()
        bits = 0.0
        for j in range(q.shape[1]):
            _, cnt = np.unique(q[:, j], return_counts=True)
            p = cnt / Q
            bits += -(p * np.log2(p)).sum()
        return bits / (C * self.n_t)


# =========================================================================== #
# Judges / evaluators
# =========================================================================== #

class _Resample(nn.Module):
    """Linear time-resampling to the 250 samples EEGProjector's positional
    encoding expects (used for MEG's 201-sample epochs). Differentiable."""

    def __init__(self, inner, n_t):
        super().__init__()
        self.inner, self.n_t = inner, n_t

    def forward(self, x):
        return self.inner(F.interpolate(x, size=250, mode="linear", align_corners=False))


def make_attn_judge(n_ch, hidden=128, out_dim=512, n_t=250):
    import sys
    sys.path.insert(0, str(ROOT))
    from clip_proj import EEGProjector
    m = EEGProjector(n_channels=n_ch, hidden=hidden, out_dim=out_dim, n_attn=2)
    return m if n_t == 250 else _Resample(m, n_t)


class NICEJudge(nn.Module):
    """NICE (Song et al., ICLR 2024) TSConv EEG encoder + projection head.

    Temporal conv (1x25) -> avgpool (1x51, stride 5) -> BN/ELU -> spatial conv
    (C x 1) -> BN/ELU -> dropout -> 1x1 conv -> flatten -> proj to 512.
    A different architecture family from our attention projector: used as an
    *independent* evaluator (and optionally as an alternative judge).
    """

    def __init__(self, n_ch=63, n_t=250, out_dim=512, emb=40, drop=0.5):
        super().__init__()
        self.tsconv = nn.Sequential(
            nn.Conv2d(1, 40, (1, 25), (1, 1)),
            nn.AvgPool2d((1, 51), (1, 5)),
            nn.BatchNorm2d(40), nn.ELU(),
            nn.Conv2d(40, 40, (n_ch, 1), (1, 1)),
            nn.BatchNorm2d(40), nn.ELU(),
            nn.Dropout(drop),
            nn.Conv2d(40, emb, (1, 1)),
        )
        with torch.no_grad():
            f = self.tsconv(torch.zeros(1, 1, n_ch, n_t)).numel()
        self.proj = nn.Sequential(nn.Linear(f, out_dim))
        self.res = nn.Sequential(nn.GELU(), nn.Linear(out_dim, out_dim), nn.Dropout(drop))
        self.ln = nn.LayerNorm(out_dim)

    def forward(self, x):
        h = self.tsconv(x.unsqueeze(1)).flatten(1)
        h = self.proj(h)
        h = self.ln(h + self.res(h))
        return F.normalize(h, dim=-1)


class LinearJudge(nn.Module):
    """Flatten -> Linear -> residual MLP -> LN (the EEGProjectLayer used by
    Wu et al. 2025 / UBP). Strong, cheap, and a third architecture family."""

    def __init__(self, n_ch=63, n_t=250, out_dim=512, drop=0.3):
        super().__init__()
        self.lin = nn.Linear(n_ch * n_t, out_dim)
        self.res = nn.Sequential(nn.GELU(), nn.Linear(out_dim, out_dim), nn.Dropout(drop))
        self.ln = nn.LayerNorm(out_dim)

    def forward(self, x):
        h = self.lin(x.flatten(1))
        return F.normalize(self.ln(h + self.res(h)), dim=-1)


class ConceptClassifier(nn.Module):
    """Attention-projector body + linear head (train.py HoldoutClassifier)."""

    def __init__(self, n_ch, n_classes, hidden=128, n_t=250, cosine_scale=None):
        super().__init__()
        self.body = make_attn_judge(n_ch, hidden=hidden, out_dim=hidden * 2, n_t=n_t)
        self.cls = nn.Linear(hidden * 2, n_classes)
        self.cosine_scale = cosine_scale       # None = plain linear head (held-out classifier)

    def forward(self, x):
        h = self.body(x)
        if self.cosine_scale is None:
            return self.cls(h)
        # cosine classifier: unit features x unit class weights, scaled (needed for many classes)
        return self.cosine_scale * h @ F.normalize(self.cls.weight, dim=-1).t()


def info_nce(a, b, temp=0.07):
    b = F.normalize(b, dim=-1)
    logits = a @ b.t() / temp
    t = torch.arange(a.shape[0], device=a.device)
    return 0.5 * (F.cross_entropy(logits, t) + F.cross_entropy(logits.t(), t))


def freeze(m):
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def train_judge(model, d, target="img", epochs=12, batch=256, lr=5e-4, wd=1e-4,
                seed=0, eval_every=0, tag="judge"):
    """Contrastive EEG->CLIP judge on the train split (all subjects' train data
    if d['x_train'] is pooled). target: 'img' or 'txt'."""
    seed_all(seed)
    model = model.to(DEV).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    n = d["x_train"].shape[0]
    steps = epochs * math.ceil(n / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    tgt = d["t_img"] if target == "img" else d["t_txt"]
    for ep in range(epochs):
        for b in batches(n, batch, True):
            b = b.to(DEV)
            loss = info_nce(model(getx(d, b)), tgt[b])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
        if eval_every and (ep + 1) % eval_every == 0:
            r = retrieval(embed(model, d["views"]["avg80"][0]), d["views"]["avg80"][1], d)
            log(f"  [{tag}] ep {ep+1}/{epochs} avg80 img top5={r['img_top5']:.3f}")
            model.train()
    return freeze(model)


def train_classifier(d, steps=4000, batch=256, K=5, seed=0, lr=3e-4):
    """Independent concept classifier on 75% of raw test reps (never sees a
    codec, never shares a loss with one). Train.py recipe: K-rep averages."""
    seed_all(seed)
    tr = d["holdout_train"]                         # (N, R', C, T) cpu
    n, r = tr.shape[:2]
    trg = tr.half().to(DEV)
    clf = ConceptClassifier(d["C"], n, n_t=d["T"]).to(DEV).train()
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(steps):
        c = torch.randint(0, n, (batch,), device=DEV)
        k = int(torch.randint(1, K + 1, (1,)))
        reps = torch.rand(batch, r, device=DEV).argsort(1)[:, :k]
        xb = trg[c[:, None], reps].float().mean(1)
        loss = F.cross_entropy(clf(xb), c)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(clf.parameters(), 1.0)
        opt.step()
    del trg
    return freeze(clf)


def train_train_classifier(d, epochs=6, batch=256, seed=0, lr=5e-4, cosine_scale=None):
    """Category judge for multi-judge training: classify the 1,654 TRAIN
    concepts from train-split EEG (no test data involved)."""
    seed_all(seed)
    clf = ConceptClassifier(d["C"], d["n_train_concepts"], n_t=d["T"], cosine_scale=cosine_scale).to(DEV).train()
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=1e-4)
    n = d["x_train"].shape[0]
    steps = epochs * math.ceil(n / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    for _ in range(epochs):
        for b in batches(n, batch, True):
            b = b.to(DEV)
            loss = F.cross_entropy(clf(getx(d, b)), d["y_train"][b])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(clf.parameters(), 1.0)
            opt.step(); sched.step()
    return freeze(clf)


# =========================================================================== #
# Evaluation
# =========================================================================== #

@torch.no_grad()
def embed(model, x, batch=250):
    out = []
    for i in range(0, x.shape[0], batch):
        out.append(model(x[i:i + batch].to(DEV).float()).float().cpu())
    return torch.cat(out)


def _topk(emb, gallery, gold, ks=(1, 5)):
    sims = F.normalize(emb, dim=-1) @ F.normalize(gallery, dim=-1).t()
    ranks = sims.topk(max(ks), dim=-1).indices
    return {k: (ranks[:, :k] == gold[:, None]).any(1).float() for k in ks}


def retrieval(emb, row, d, per_query=False):
    hi = _topk(emb, d["img_gallery"], row)
    ht = _topk(emb, d["txt_gallery"], row)
    r = {"img_top1": hi[1].mean().item(), "img_top5": hi[5].mean().item(),
         "txt_top1": ht[1].mean().item(), "txt_top5": ht[5].mean().item()}
    if per_query:
        r["_img_hit5"] = hi[5].numpy().astype(np.uint8)
        r["_img_hit1"] = hi[1].numpy().astype(np.uint8)
    return r


@torch.no_grad()
def reconstruct(codec, x, batch=1000, **kw):
    """Run a codec over x (cpu). Returns (x_hat cpu fp32, bpp per epoch np)."""
    xs, bs = [], []
    for i in range(0, x.shape[0], batch):
        xb = x[i:i + batch].to(DEV).float()
        xh, bpp = codec.roundtrip(xb, **kw)
        xs.append(xh.float().cpu()); bs.append(bpp.float().cpu())
    return torch.cat(xs), torch.cat(bs).numpy()


@torch.no_grad()
def ct_views(xh_single, d):
    """Average decoded single trials (what an archive of compressed trials yields)."""
    N, R = d["n_test"], d["r_test"]
    x = xh_single.reshape(N, R, *xh_single.shape[1:])
    out = {"avg80_ct": x.mean(1)}
    if d.get("avg4_perm") is not None:
        p = d["avg4_perm"]; g = len(p) // 4
        out["avg4_ct"] = x[:, p].reshape(N, g, 4, *x.shape[2:]).mean(2).reshape(-1, *x.shape[2:])
    return out


def evaluate_recon(xhat_views, d, judges, clf=None, x_views=None, per_query=False,
                   hold_views=None):
    """xhat_views: {view: x_hat}. judges: {name: model}. Returns nested dict."""
    out = {}
    for v, xh in xhat_views.items():
        base = v[:-3] if v.endswith("_ct") else v      # *_ct = compress single trials, then average
        row = d["views"][base][1]
        r = {}
        if x_views is not None:
            r["mse"] = F.mse_loss(xh, x_views[base]).item()
            var = x_views[base].var().item()
            r["var_explained"] = 1 - r["mse"] / var
        for jn, j in judges.items():
            r[jn] = retrieval(embed(j, xh), row, d, per_query=per_query and v == "single")
        out[v] = r
    if clf is not None and hold_views is not None:
        for v, (xh, row) in hold_views.items():
            hit = (embed_logits(clf, xh).argmax(-1) == row).float()
            out.setdefault("holdout", {})[v] = hit.mean().item()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


@torch.no_grad()
def embed_logits(clf, x, batch=250):
    out = []
    for i in range(0, x.shape[0], batch):
        out.append(clf(x[i:i + batch].to(DEV).float()).float().cpu())
    return torch.cat(out)


# =========================================================================== #
# Codec training
# =========================================================================== #

def task_loss(xh, sel, d, judges_cfg):
    """judges_cfg: list of (model, kind, weight) with kind in img|txt|cls."""
    tot = 0.0
    for j, kind, w in judges_cfg:
        if kind == "img":
            tot = tot + w * (1 - F.cosine_similarity(j(xh), F.normalize(d["t_img"][sel], dim=-1), dim=-1)).mean()
        elif kind == "txt":
            tot = tot + w * (1 - F.cosine_similarity(j(xh), F.normalize(d["t_txt"][sel], dim=-1), dim=-1)).mean()
        elif kind == "cls":
            tot = tot + w * F.cross_entropy(j(xh), d["y_train"][sel])
        elif kind == "bce":
            tot = tot + w * F.binary_cross_entropy_with_logits(j(xh), d["y_train"][sel])
        elif kind == "feat":
            # feature-matching to the judge's embedding of the ORIGINAL epoch
            with torch.no_grad():
                tgt = j(getx(d, sel))
            tot = tot + w * (1 - F.cosine_similarity(j(xh), tgt, dim=-1)).mean()
    return tot


def train_codec(codec, d, lam_rate, judges_cfg=(), epochs=6, batch=256, lr=2e-3,
                idx=None, seed=0, prefix_sampler=None, rvq=False, lam_commit=0.25,
                warm_lr=None):
    """Train codec with L = MSE + lam_rate*bpp + task(judges). In-place."""
    seed_all(seed)
    codec = codec.to(DEV).train()
    opt = torch.optim.Adam(codec.parameters(), lr=lr)
    n_all = d["x_train"].shape[0]
    idx = torch.arange(n_all, device=DEV) if idx is None else idx
    n = idx.numel()
    steps = epochs * math.ceil(n / batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    for _ in range(epochs):
        for b in batches(n, batch, True):
            sel = idx[b.to(DEV)]
            x = getx(d, sel)
            if rvq:
                d_use = prefix_sampler() if prefix_sampler else None
                xh, commit = codec(x, d_use)
                loss = F.mse_loss(xh, x) + lam_commit * commit
            else:
                k = prefix_sampler() if prefix_sampler else None
                xh, bpp = codec(x, k)
                loss = F.mse_loss(xh, x) + lam_rate * bpp
            if judges_cfg:
                loss = loss + task_loss(xh, sel, d, judges_cfg)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(codec.parameters(), 5.0)
            opt.step(); sched.step()
    return codec.eval()


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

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
