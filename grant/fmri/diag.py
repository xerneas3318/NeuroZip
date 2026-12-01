"""Diagnostic / calibration on sub-01 (calibration subject; sub-02/03 are untouched
replications). One judge + one shared fidelity warm start, then several branch
variants (fid and nz with the SAME recipe per variant). Reports, per codec:
judge cos-to-target and 720-way train-concept top5 on a quarter of TRAIN trials,
100-way top5 on TEST single trials and on avg12_dec (mean of decoded singles),
under the training MLP judge and the independent ridge.
usage: python grant/fmri/diag.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_fmri as E

torch.cuda.set_per_process_memory_fraction(0.28)
E.CENTER = True
LAM = 1.0
d = E.load("sub-01"); D = d["D"]
J = E.train_judge(E.MLPJudge(D), d, 60, seed=0, noise=1.0)
R, _ = E.fit_ridge(d, 0)
X = d["x_train"].float(); mu = X.mean(0, keepdim=True).cpu()
_, S, V = torch.svd_lowrank(X.cpu() - mu, q=288, niter=4)
pca = (V.to(E.DEV), (S / (X.shape[0] - 1) ** 0.5).to(E.DEV), mu.to(E.DEV))
xs, rows = d["views"]["single"]
sub = torch.arange(0, X.shape[0], 4)


def report(tag, f):
    xtr = f(X[sub].cpu()); xte = f(xs)
    avg = xte.reshape(d["Nte"], d["R"], D).mean(1)
    out = []
    for jn, j in (("mlp", J), ("ridge", R)):
        etr = E.embed(j, xtr)
        cls = d["cls"][sub.to(E.DEV)].cpu()
        t5tr = ((etr @ d["U"].cpu().t()).topk(5, -1).indices == cls[:, None]).any(1).float().mean().item()
        t5te = E.retrieval(E.embed(j, xte), rows, d["gallery"])["top5"]
        t5av = E.retrieval(E.embed(j, avg), torch.arange(d["Nte"]), d["gallery"])["top5"]
        out.append(f"{jn} tr720 {t5tr:.2f} te1 {t5te:.3f} avg12d {t5av:.2f}")
    mse = ((xte - xs) ** 2).mean().item()
    print(f"{tag:28s} mse1 {mse:.3f} | " + " | ".join(out), flush=True)


report("raw", lambda x: x)
for hidden in (0, 512):
    mk = lambda: E.LinResCodec(D, 256, hidden, pca=pca)
    base = E.train_codec(mk(), d, LAM, epochs=20, seed=0)
    st = {k: v.clone() for k, v in base.state_dict().items()}
    report(f"h{hidden} base", lambda x: E.reconstruct(base, x)[0])
    variants = [("all e20 lr5e-4", dict(epochs=20, lr=5e-4)),
                ("dec e20 lr5e-4", dict(epochs=20, lr=5e-4, parts="dec")),
                ("all e5 lr2e-4", dict(epochs=5, lr=2e-4)),
                ("all e20 noise1", dict(epochs=20, lr=5e-4, in_noise=1.0)),
                ("dec e20 noise1", dict(epochs=20, lr=5e-4, parts="dec", in_noise=1.0))]
    for vn, kw in variants:
        for lt in (0.0, 0.3, 1.0):
            m = mk().to(E.DEV); m.load_state_dict(st)
            m = E.train_codec(m, d, LAM, J if lt > 0 else None, lt, seed=1, **kw)
            report(f"h{hidden} {vn} task{lt}", lambda x, m=m: E.reconstruct(m, x)[0])
