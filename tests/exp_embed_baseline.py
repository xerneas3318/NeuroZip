"""The "just store the embedding" baseline, plus held-out tasks.

Question 1 (target task). If the codec only keeps what judge A needs, why not
store A's 512-d embedding? We store A(raw) per epoch at fp16 / int8 / binary
and score CLIP image retrieval exactly as for the codecs (judge A, 200-way).

Question 2 (held-out tasks). Does the stored format still serve tasks that
neither the codec nor the embedding was trained for? Four tasks, each with
ground truth computed from the raw single trial:
  session   which of the 4 recording sessions the trial came from (4-way;
            a non-stimulus property). Decoder: logistic regression on
            log band-power features, trained on RAW train-split epochs.
  alpha     occipital 8-13 Hz log power (brain state)
  theta     frontal 4-7 Hz log power
  evoked    occipito-temporal amplitude in the grand-average evoked window
            (window chosen on the TRAIN split, never on test)
Codecs: the raw-trained decoder / feature formula is applied to the
reconstruction as-is (conservative for codecs). Embeddings: a decoder is
trained on the stored embeddings of the train split (generous to the
embedding). Metric: session accuracy; Pearson r with the raw value for the rest.

Codec protocol identical to exp_subjects.py / exp_indep_judge.py.

Run:  python tests/exp_embed_baseline.py [--subjects ...] [--seed 0]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import data as td
from codec import EEGCodec
from exp_subjects import (C_LAT, HIDDEN, N_CH, N_T, BPP_FACTOR, TIERS, LAMBDA_TASK, DEV,
                          seed_all, load_subject, train_judge, train_codec, topk)

OUT = ROOT / "tests" / "results" / "EMBED_BASELINE.json"
SAMPLES = N_CH * N_T                                   # 15,750 samples per epoch
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
OCC = ["O1", "Oz", "O2", "PO3", "POz", "PO4"]
FRONT = ["AFz", "F1", "F2", "FCz", "FC1", "FC2"]
OT = ["PO7", "PO8", "P7", "P8", "O1", "O2"]


# ----------------------------------------------------------------------------- features
def logpow(x, lo, hi):
    """x (B, C, T) at 250 Hz, T=250 -> 1 Hz bins. Returns (B, C) log mean power."""
    p = torch.fft.rfft(x, dim=-1).abs().pow(2)
    return torch.log(p[..., lo:hi + 1].mean(-1) + 1e-6)


def session_feats(x):
    f = [logpow(x, lo, hi) for lo, hi in BANDS] + [x.mean(-1), torch.log(x.std(-1) + 1e-6)]
    return torch.cat(f, dim=1)                          # (B, 63*7)


class Tasks:
    def __init__(self, ch_names, evoked_win):
        ix = lambda names: [ch_names.index(c) for c in names]
        self.occ, self.front, self.ot = ix(OCC), ix(FRONT), ix(OT)
        self.w0, self.w1 = evoked_win

    def regress(self, x):
        return {"alpha": logpow(x[:, self.occ], 8, 13).mean(1),
                "theta": logpow(x[:, self.front], 4, 7).mean(1),
                "evoked": x[:, self.ot, self.w0:self.w1].mean((1, 2))}


def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


def fit_logreg(X, y, n_cls, steps=400, wd=1e-3):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    W = torch.zeros(X.shape[1], n_cls, device=DEV, requires_grad=True)
    b = torch.zeros(n_cls, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=0.05)
    Xn = (X - mu) / sd
    for _ in range(steps):
        loss = F.cross_entropy(Xn @ W + b, y) + wd * W.pow(2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    W, b = W.detach(), b.detach()
    return lambda Z: ((Z - mu) / sd @ W + b).argmax(-1)


def fit_ridge(X, y, lam=10.0):
    mu, ym = X.mean(0), y.mean()
    Xc = X - mu
    w = torch.linalg.solve(Xc.t() @ Xc + lam * torch.eye(X.shape[1], device=DEV), Xc.t() @ (y - ym))
    return lambda Z: (Z - mu) @ w + ym


# ----------------------------------------------------------------------------- helpers
@torch.no_grad()
def batched(fn, x, batch=1024):
    return torch.cat([fn(x[i:i + batch].to(DEV).float()) for i in range(0, x.shape[0], batch)])


def quantize(E, E_train, mode):
    if mode == "fp16":
        return E.half().float(), 512 * 16
    if mode == "int8":
        s = E_train.abs().amax(0) / 127
        return (torch.round(E / s).clamp(-127, 127) * s), 512 * 8
    if mode == "binary":
        return torch.sign(E - E_train.mean(0)), 512
    raise ValueError(mode)


def run_subject(subject, args, log):
    t0 = time.time()
    seed_all(args.seed)
    d = load_subject(subject)
    raw = torch.load(td.EEG_DIR / subject / "test.pt", weights_only=False, map_location="cpu")
    ch_names = list(raw["ch_names"])
    sess_test = torch.from_numpy(np.asarray(raw["session"]).reshape(-1)).long().to(DEV)
    raw_tr = torch.load(td.EEG_DIR / subject / "train.pt", weights_only=False, map_location="cpu")
    sess_train = torch.from_numpy(np.asarray(raw_tr["session"]).reshape(-1)).long().to(DEV)
    del raw, raw_tr

    # evoked window from the TRAIN grand average (occipito-temporal trough, 50..150)
    ot = [ch_names.index(c) for c in OT]
    ga = d["x_train"][:, ot].float().mean((0, 1))
    c = int(torch.argmin(ga[50:150]).item()) + 50
    tasks = Tasks(ch_names, (c - 8, c + 8))

    projA = train_judge(d, args.judge_epochs, log=lambda s: None)
    xs, rows = d["views"]["single"]
    xa, rowa = d["views"]["avg80"]

    # ground truth on raw test single trials, and raw-trained session decoder
    T_raw = batched(lambda z: torch.stack(list(tasks.regress(z).values()), 1), xs)
    task_names = ["alpha", "theta", "evoked"]
    S_tr = batched(session_feats, d["x_train"])
    sess_clf = fit_logreg(S_tr, sess_train, 4)
    res = {"seed": args.seed, "evoked_window_samples": [c - 8, c + 8],
           "raw": {"session_acc": round(float((sess_clf(batched(session_feats, xs)) == sess_test)
                                              .float().mean()), 4),
                   "retrieval_single": topk(batched(projA, xs).cpu(), d["img_gallery"], rows),
                   "retrieval_avg80": topk(batched(projA, xa).cpu(), d["img_gallery"], rowa)}}

    # ---------------- embedding baselines
    E_tr = batched(projA, d["x_train"])
    T_tr = batched(lambda z: torch.stack(list(tasks.regress(z).values()), 1), d["x_train"])
    E_te = batched(projA, xs)
    res["embedding"] = {}
    for mode in ("fp16", "int8", "binary"):
        Q_tr, bits = quantize(E_tr, E_tr, mode)
        Q_te, _ = quantize(E_te, E_tr, mode)
        avg = F.normalize(Q_te.reshape(-1, 80, Q_te.shape[1]).mean(1), dim=-1)
        r = {"bpp": round(bits / SAMPLES, 4), "ratio_vs_fp16": round(16 * SAMPLES / bits, 1),
             "retrieval_single": topk(Q_te.cpu(), d["img_gallery"], rows),
             "retrieval_avg80": topk(avg.cpu(), d["img_gallery"], rowa)}
        clf = fit_logreg(Q_tr, sess_train, 4)
        r["session_acc"] = round(float((clf(Q_te) == sess_test).float().mean()), 4)
        for j, name in enumerate(task_names):
            reg = fit_ridge(Q_tr, T_tr[:, j])
            r[f"{name}_r"] = round(pearson(reg(Q_te), T_raw[:, j]), 4)
        res["embedding"][mode] = r
        log(f"[{subject}] emb {mode}: bpp={r['bpp']} single top5={r['retrieval_single']['top5']:.3f} "
            f"sess={r['session_acc']:.3f} " + " ".join(f"{n}={r[n + '_r']:.3f}" for n in task_names))
    del E_tr, T_tr, S_tr

    # ---------------- codecs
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
        res["tiers"][tag] = {}
        for name, cdc in (("fidelity", fid), ("neurozip", nz)):
            with torch.no_grad():
                rec = lambda z: cdc.decoder(torch.round(cdc.encoder(z)))
                bits = batched(lambda z: cdc.prior.bits(torch.round(cdc.encoder(z))).reshape(1), xa)
                Xh = batched(rec, xs)
                Xha = batched(rec, xa)
                # session decoder trained on this codec's own train reconstructions
                S_h_tr = batched(lambda z: session_feats(rec(z)), d["x_train"])
            S_h = batched(session_feats, Xh)
            own_clf = fit_logreg(S_h_tr, sess_train, 4)
            r = {"bpp": round(float(bits.mean()) * BPP_FACTOR, 4),
                 "retrieval_single": topk(batched(projA, Xh).cpu(), d["img_gallery"], rows),
                 "retrieval_avg80": topk(batched(projA, Xha).cpu(), d["img_gallery"], rowa),
                 "session_acc": round(float((own_clf(S_h) == sess_test).float().mean()), 4),
                 "session_acc_rawclf": round(float((sess_clf(S_h) == sess_test).float().mean()), 4)}
            del S_h_tr
            T_h = batched(lambda z: torch.stack(list(tasks.regress(z).values()), 1), Xh)
            for j, nm in enumerate(task_names):
                r[f"{nm}_r"] = round(pearson(T_h[:, j], T_raw[:, j]), 4)
            res["tiers"][tag][name] = r
            del Xh, Xha
        f, z = res["tiers"][tag]["fidelity"], res["tiers"][tag]["neurozip"]
        log(f"[{subject}] {tag}: bpp fid={f['bpp']} nz={z['bpp']} | single top5 fid={f['retrieval_single']['top5']:.3f} "
            f"nz={z['retrieval_single']['top5']:.3f} | sess fid={f['session_acc']:.3f} nz={z['session_acc']:.3f} | "
            + " ".join(f"{nm} fid={f[nm + '_r']:.3f} nz={z[nm + '_r']:.3f}" for nm in task_names))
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
    allres["config"] = {**vars(args), "tiers": TIERS, "lambda_task": LAMBDA_TASK, "bands": BANDS,
                        "occ": OCC, "front": FRONT, "ot": OT}
    log = lambda s: print(s, flush=True)
    for s in args.subjects:
        if s in allres.get("subjects", {}) and not args.force:
            log(f"[{s}] already done; skipping"); continue
        allres.setdefault("subjects", {})[s] = run_subject(s, args, log)
        out.write_text(json.dumps(allres, indent=1))
        log(f"[{s}] done in {allres['subjects'][s]['secs']}s")


if __name__ == "__main__":
    main()
