"""Task-aware compression beyond EEG: one protocol for any labelled multichannel signal (grant/mods.py).

Same codec family and baselines as the EEG work, with the judge swapped for the modality's own task:
  judge  "J"   : 1-D CNN classifier trained on RAW train windows (frozen). Its embedding is used for feature
                 matching (label-free at compression time); its logits for the labelled task term.
  evaluators   : never in any codec loss, trained on raw train windows only:
                 "cnn2" a different CNN (other kernels/width/seed), "lin" a linear model on per-channel log power
                 spectra (shift-invariant). The judge's own score is reported separately (biased).
Codecs (rate weights lam in LAMS, shared fidelity warm start, same steps):
  fid      MSE + rate
  nz_task  + task loss through the judge's logits (CE or BCE: needs labels when compressing)
  nz_feat  + cosine to the judge embedding of the original window (label-free)
  dct      classical DCT transform codec grid (keep x step), entropy-coded
  hybrid   DCT low-pass base + post-filter + fixed-length RQ residual, fid vs nz_feat
Metrics: multilabel -> macro AUROC; multiclass -> accuracy, balanced accuracy, macro AUROC.
Rate: bits per stored sample (bpp); ratio = 16 / bpp vs 16-bit.
Results: grant/results/mod/<name>_s<seed>.json
"""
from __future__ import annotations

import math, os, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nzlab as L
import mods
from exp_hybrid2 import CondRQHybrid

LAMS = [float(v) for v in os.environ.get("NZ_MOD_LAMS", "0.5,0.05").split(",")]
EPOCHS = int(os.environ.get("NZ_MOD_EPOCHS", "0"))    # 0 -> scale to ~6k steps per phase
BATCH = int(os.environ.get("NZ_MOD_BATCH", "256"))    # codec batch (lower for long windows, e.g. Sleep-EDF T=3000)


# ----------------------------------------------------------------------------- models
class CNN(nn.Module):
    """Temporal CNN -> global (avg, max) pooling -> embedding -> head. `emb_only` view for feature matching."""
    def __init__(self, C, n_out, width=64, ks=(7, 7, 5, 5), emb=256, drop=0.3):
        super().__init__()
        layers, c = [], C
        for i, k in enumerate(ks):
            w = width * (2 ** min(i, 2))
            layers += [nn.Conv1d(c, w, k, padding=k // 2), nn.BatchNorm1d(w), nn.GELU(), nn.MaxPool1d(2)]
            c = w
        self.body = nn.Sequential(*layers)
        self.proj = nn.Sequential(nn.Linear(2 * c, emb), nn.GELU(), nn.Dropout(drop))
        self.head = nn.Linear(emb, n_out)

    def embed(self, x):
        h = self.body(x)
        return self.proj(torch.cat([h.mean(-1), h.amax(-1)], 1))

    def forward(self, x):
        return self.head(self.embed(x))


class Linear(nn.Module):
    """Shift-invariant linear evaluator: per-channel log power spectrum (n_bins log-spaced bands) -> linear.
    (A linear model on the raw time series is at chance for signals that are not time-locked, e.g. ECG.)"""
    def __init__(self, C, T, n_out, n_bins=32):
        super().__init__()
        f = T // 2 + 1
        edges = np.unique(np.round(np.geomspace(1, f, n_bins + 1)).astype(int))
        W = torch.zeros(len(edges) - 1, f)
        for i in range(len(edges) - 1):
            W[i, edges[i]:max(edges[i + 1], edges[i] + 1)] = 1
        self.register_buffer("W", W / W.sum(1, keepdim=True))
        self.norm = nn.BatchNorm1d(C * W.shape[0], affine=False)
        self.fc = nn.Linear(C * W.shape[0], n_out)

    def forward(self, x):
        p = torch.log(torch.fft.rfft(x.float(), dim=-1).abs() ** 2 @ self.W.t() + 1e-6)
        return self.fc(self.norm(p.flatten(1)))


class DCTTop:
    """Energy-ordered transform codec: per channel, keep the k DCT coefficients with the highest TRAIN variance
    (not just the lowest frequencies), scale by their train std, uniform quantization, empirical-entropy rate.
    The fair classical baseline for broadband signals (EMG), where low-pass DCT discards the task band."""
    def __init__(self, x_train, T, k, step, n=4000):
        M = L.DCTCodec(T, T, 1.0, torch.ones(1, T)).M
        g = torch.Generator().manual_seed(0)
        idx = torch.randperm(x_train.shape[0], generator=g)[:n]
        c = x_train[idx].to(L.DEV).float() @ M.t()                       # (n, C, T)
        var = c.var(0)                                                    # (C, T)
        self.sel = var.topk(k, dim=1).indices                             # (C, k)
        self.std = var.gather(1, self.sel).sqrt().clamp_min(1e-4)         # (C, k)
        self.M, self.T, self.k, self.step = M, T, k, step

    @torch.no_grad()
    def roundtrip(self, x):
        c = x @ self.M.t()
        ck = c.gather(2, self.sel[None].expand(x.shape[0], -1, -1)) / self.std
        q = torch.round(ck / self.step)
        full = torch.zeros_like(c)
        full.scatter_(2, self.sel[None].expand(x.shape[0], -1, -1), q * self.step * self.std)
        return full @ self.M, q

    @torch.no_grad()
    def rate_bpp(self, x, batch=2000):
        qs = torch.cat([self.roundtrip(x[i:i + batch].to(L.DEV).float())[1].to(torch.int32).cpu()
                        for i in range(0, x.shape[0], batch)])
        Q, C, K = qs.shape
        q = qs.reshape(Q, -1).numpy()
        bits = 0.0
        for j in range(q.shape[1]):
            _, cnt = np.unique(q[:, j], return_counts=True)
            p = cnt / Q
            bits += -(p * np.log2(p)).sum()
        return bits / (C * self.T)


class EmbView(nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, x):
        return self.m.embed(x)


def train_clf(model, d, epochs, lr=1e-3, wd=1e-4, batch=128, seed=0):
    L.seed_all(seed)
    model = model.to(L.DEV).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    n = d["x_train"].shape[0]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * math.ceil(n / batch))
    for _ in range(epochs):
        for b in L.batches(n, batch, True):
            b = b.to(L.DEV)
            out = model(L.getx(d, b))
            y = d["y_train"][b]
            if d["task"] == "multilabel":
                loss = F.binary_cross_entropy_with_logits(out, y)
            elif d["task"] == "embedding":
                loss = L.info_nce(F.normalize(out, dim=-1), y)
            else:
                loss = F.cross_entropy(out, y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    return L.freeze(model)


@torch.no_grad()
def predict(model, x, batch=512):
    return torch.cat([model(x[i:i + batch].to(L.DEV).float()).float().cpu() for i in range(0, x.shape[0], batch)])


def metrics(logits, y, task):
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    y = y.numpy() if torch.is_tensor(y) else y
    if task == "embedding":
        # retrieval of each window's own target embedding among all test targets (cosine);
        # rank = mean percentile of the correct target (chance 0.5), top5 = within 5 best (chance 5/N)
        e = F.normalize(logits, dim=-1); t = F.normalize(torch.as_tensor(y), dim=-1)
        sim = e @ t.t()
        rank = (sim > sim.diag()[:, None]).float().sum(1)
        return {"pct": float(1 - (rank / (len(y) - 1)).mean()), "top5": float((rank < 5).float().mean())}
    if task == "multilabel":
        p = torch.sigmoid(logits).numpy()
        aucs = [roc_auc_score(y[:, k], p[:, k]) for k in range(y.shape[1]) if 0 < y[:, k].sum() < len(y)]
        return {"auc": float(np.mean(aucs))}
    p = torch.softmax(logits, -1).numpy()
    pred = p.argmax(1)
    out = {"acc": float((pred == y).mean()), "bacc": float(balanced_accuracy_score(y, pred))}
    try:
        out["auc"] = float(roc_auc_score(y, p, multi_class="ovr", average="macro"))
    except ValueError:
        pass
    return out


# ----------------------------------------------------------------------------- main
def run(name, seed=0):
    out = L.RESULTS / "mod" / f"{name}_s{seed}.json"
    res = L.json.loads(out.read_text()) if out.exists() else {}
    extra = os.environ.get("NZ_MOD_EXTRA", "")             # e.g. "dcte": add a section to a finished run
    if "secs" in res and not extra:
        return
    t0 = time.time()
    raw = mods.load(name)
    task, K, C, T = raw["task"], int(raw["n_classes"]), int(raw["C"]), int(raw["T"])
    ydt = torch.long if task == "multiclass" else torch.float32
    d = {"x_train": torch.from_numpy(raw["x_train"]), "y_train": torch.as_tensor(raw["y_train"], dtype=ydt).to(L.DEV),
         "task": task}
    if task == "embedding":
        d["t_img"] = d["y_train"]                       # nz_task = cosine to the target embedding (as EEG/CLIP)
    if torch.cuda.is_available():
        d["x_train"] = d["x_train"].pin_memory()
    xte = torch.from_numpy(raw["x_test"]).float()
    yte = torch.as_tensor(raw["y_test"], dtype=ydt)
    n = d["x_train"].shape[0]
    ep = EPOCHS or max(5, min(60, round(6000 * BATCH / n)))
    jep = max(5, min(80, round(8000 * 128 / n)))
    res.update({"name": name, "task": task, "C": C, "T": T, "n_train": n, "n_test": int(xte.shape[0]), "codec_batch": BATCH,
                "codec_epochs": ep, "judge_epochs": jep, "meta": raw.get("meta", "")})
    L.log(f"[{name}] C={C} T={T} train={n} test={xte.shape[0]} task={task} K={K} codec_ep={ep} judge_ep={jep}")

    J = train_clf(CNN(C, K), d, jep, seed=seed)
    E = {"judge": J,
         "cnn2": train_clf(CNN(C, K, width=48, ks=(11, 9, 5), emb=128, drop=0.5), d, jep, seed=seed + 100),
         "lin": train_clf(Linear(C, T, K), d, jep, lr=3e-3, wd=1e-3, seed=seed + 200)}
    Jemb = EmbView(J)
    feat_task = {"multilabel": "bce", "multiclass": "cls", "embedding": "img"}[task]

    def score(xh):
        r = {"mse": float(((xh - xte) ** 2).mean())}
        for k, m in E.items():
            r[k] = metrics(predict(m, xh), yte, task)
        return r

    def line(tag, r):
        main = {"multilabel": "auc", "multiclass": "bacc", "embedding": "pct"}[task]
        L.log(f"[{name}] {tag:28s} bpp={r.get('bpp', 16):.4f} mse={r['mse']:.3f} "
              + " ".join(f"{k}={r[k][main]:.3f}" for k in E))

    if "raw" not in res:
        res["raw"] = score(xte); res["raw"]["bpp"] = 16.0; line("raw", res["raw"])

    # ---- DCT grid
    res.setdefault("dct", {})
    for kf in (64, 32, 16, 8, 4):
        keep = max(2, round(T / kf))
        std = L.DCTCodec.fit_std(d["x_train"], T, keep, n=2000)
        for step in (1.0, 2.0, 4.0):
            key = f"{keep}_{step}"
            if key in res["dct"]:
                continue
            dc = L.DCTCodec(T, keep, step, std)
            xh = torch.cat([dc.roundtrip(xte[i:i + 1000].to(L.DEV))[0].cpu() for i in range(0, xte.shape[0], 1000)])
            r = score(xh); r["bpp"] = float(dc.rate_bpp(xte)); res["dct"][key] = r; line(f"dct keep={keep} step={step}", r)
    L.save_json(res, out)

    # ---- energy-ordered DCT (fair classical baseline for broadband signals)
    if "dcte" in extra or "dcte" not in res:
        res.setdefault("dcte", {})
        for kf in (64, 32, 16, 8, 4):
            k = max(2, round(T / kf))
            for step in (1.0, 2.0, 4.0):
                key = f"{k}_{step}"
                if key in res["dcte"]:
                    continue
                dc = DCTTop(d["x_train"], T, k, step)
                xh = torch.cat([dc.roundtrip(xte[i:i + 1000].to(L.DEV))[0].cpu() for i in range(0, xte.shape[0], 1000)])
                r = score(xh); r["bpp"] = float(dc.rate_bpp(xte)); res["dcte"][key] = r; line(f"dcte k={k} step={step}", r)
        res["dcte_note"] = "evaluators retrained in this pass (same seeds)" if extra else ""
        L.save_json(res, out)
        if extra:
            return

    # ---- learned codecs
    res.setdefault("codecs", {})
    for lam in LAMS:
        lk = str(lam)
        if lk in res["codecs"] and len(res["codecs"][lk]) == 3:
            continue
        L.seed_all(seed)
        warm = L.train_codec(L.Codec(C, T), d, lam, (), ep, seed=seed, batch=BATCH)
        st = {k: v.clone() for k, v in warm.state_dict().items()}
        res["codecs"][lk] = {}
        for obj, cfg in (("fid", ()), ("nz_task", [(J, feat_task, 3.0 if task == "embedding" else 1.0)]),
                         ("nz_feat", [(Jemb, "feat", 3.0)])):
            m = L.Codec(C, T).to(L.DEV); m.load_state_dict(st)
            m = L.train_codec(m, d, lam, cfg, ep, seed=seed + 1, lr=1e-3, batch=BATCH)
            xh, b = L.reconstruct(m, xte)
            r = score(xh); r["bpp"] = float(np.mean(b)); res["codecs"][lk][obj] = r; line(f"lam={lam} {obj}", r)
            L.save_json(res, out)

    # ---- hybrid (DCT base + post-filter + fixed-length RQ residual)
    res.setdefault("hybrid", {})
    for kf, depth in ((32, 2), (32, 4), (16, 2)):
        hk = f"keep{max(2, round(T / kf))}_rq{depth}"
        if hk in res["hybrid"] and len(res["hybrid"][hk]) == 2:
            continue
        keep = max(2, round(T / kf))
        std = L.DCTCodec.fit_std(d["x_train"], T, keep, n=2000)
        dct = L.DCTCodec(T, keep, 2.0, std)
        base_bpp = dct.rate_bpp(xte)
        mk = lambda: CondRQHybrid(L.RVQCodec(C, T, depth=depth, K=256), dct, base_bpp, C)
        L.seed_all(seed)
        warm = L.train_codec(mk(), d, 0.5, (), ep, seed=seed, rvq=True, batch=BATCH)
        st = {k: v.clone() for k, v in warm.state_dict().items()}
        res["hybrid"][hk] = {}
        for obj, cfg in (("fid", ()), ("nz_feat", [(Jemb, "feat", 3.0)])):
            m = mk().to(L.DEV); m.load_state_dict(st)
            m = L.train_codec(m, d, 0.5, cfg, ep, seed=seed + 1, lr=1e-3, rvq=True, batch=BATCH)
            xh, b = L.reconstruct(m, xte)
            r = score(xh); r["bpp"] = float(np.mean(b)); res["hybrid"][hk][obj] = r; line(f"hybrid {hk} {obj}", r)
            L.save_json(res, out)
    res["secs"] = time.time() - t0
    L.save_json(res, out)


if __name__ == "__main__":
    seed = int(os.environ.get("NZ_MOD_SEED", "0"))
    for nm in sys.argv[1:]:
        run(nm, seed)
        torch.cuda.empty_cache()
