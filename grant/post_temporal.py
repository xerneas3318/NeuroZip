"""Post-hoc: WHEN and WHERE does NeuroZip preserve signal relative to fidelity?

Single-trial, per-time and per-channel reconstruction error for the saved
exp_rd codecs (seed 0, every subject, every lambda), on correctly timed epochs
(0..996 ms post-onset). Tests (10,000 permutations each, per subject, Fisher-
combined): N170 window (150-200 ms), early visual window (80-130 ms, P1/N1),
late window (300-500 ms); time-resolved log error ratio curve for the figure.
Also replays the hackathon's mislabelled window (its "N170" on a -200 ms axis
= 350-400 ms post-onset) to show what that test actually measured.

Results: grant/results/temporal.json, grant/figures/temporal.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nzlab as L

WINDOWS = {"P1/N1 80-130ms": (80, 130), "N170 150-200ms": (150, 200),
           "late 300-500ms": (300, 500), "hackathon 'N170' = 350-400ms": (350, 400)}


def stats_for(subject, lams):
    tr = torch.load(L.EEG_DIR / subject / "train.pt", weights_only=False)
    x = np.asarray(tr["eeg"])
    sub = x[::4].astype(np.float32)
    mean = sub.mean(axis=(0, 1, 3)); std = sub.std(axis=(0, 1, 3)) + 1e-6
    del tr, x, sub
    te = torch.load(L.EEG_DIR / subject / "test.pt", weights_only=False)
    xt = (np.asarray(te["eeg"]).astype(np.float32) - mean[None, None, :, None]) / std[None, None, :, None]
    xs = torch.from_numpy(xt.reshape(-1, 63, 250))
    out = {}
    for lam in lams:
        errs = {}
        for kind in ("fid", "nz"):
            p = L.CKPT / "rd" / f"{subject}_s0" / f"{kind}_{lam}.pt"
            if not p.exists():
                break
            c = L.Codec().to(L.DEV); c.load_state_dict(torch.load(p, map_location=L.DEV)); c.eval()
            xh, _ = L.reconstruct(c, xs)
            e = (xh - xs) ** 2
            errs[kind] = (e.mean((0, 1)).numpy(), e.mean((0, 2)).numpy())
        if len(errs) == 2:
            out[lam] = errs
    return out


def perm_window(lr, lo, hi, n=10000, seed=0):
    w = hi - lo
    obs = lr[lo:hi].mean() - np.delete(lr, np.arange(lo, hi)).mean()
    rng = np.random.default_rng(seed)
    st = rng.integers(0, len(lr) - w, n)
    null = np.array([lr[s:s + w].mean() - np.delete(lr, np.arange(s, s + w)).mean() for s in st])
    return float(obs), float((1 + (null <= obs).sum()) / (n + 1))


def main():
    from scipy import stats
    subs = [f"sub-{i:02d}" for i in range(1, 11)]
    lams = ["0.5", "0.15", "0.05", "0.005"]
    res, curves = {}, {l: [] for l in lams}
    for s in subs:
        e = stats_for(s, lams)
        for lam, d in e.items():
            lr = np.log(d["nz"][0] / d["fid"][0])
            curves[lam].append(lr)
            for name, (a, b) in WINDOWS.items():
                o, p = perm_window(lr, a // 4, b // 4)
                res.setdefault(lam, {}).setdefault(name, []).append((o, p))
        L.log(f"temporal {s} done")
    summary = {}
    for lam in lams:
        for name in WINDOWS:
            v = res.get(lam, {}).get(name, [])
            if not v:
                continue
            o = [x[0] for x in v]; p = [x[1] for x in v]
            summary[f"{lam}|{name}"] = {"mean_stat": float(np.mean(o)), "n_sig": int(sum(q < .05 for q in p)),
                                        "n": len(p), "fisher_p": float(stats.combine_pvalues(p).pvalue)}
    L.save_json({"windows": WINDOWS, "summary": summary,
                 "curves": {l: np.mean(c, 0).tolist() for l, c in curves.items() if c}},
                L.RESULTS / "temporal.json")
    for k, v in summary.items():
        print(k, v)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 3))
    t = np.arange(250) * 4
    C = np.array(curves["0.15"])
    mu = C.mean(0); se = C.std(0, ddof=1) / np.sqrt(len(C))
    ax.plot(t, mu, color="#eb6834", lw=2, label="NeuroZip vs fidelity, λ=0.15 (10 subjects)")
    ax.fill_between(t, mu - 1.96 * se, mu + 1.96 * se, color="#eb6834", alpha=0.15, lw=0)
    ax.axhline(np.mean(mu), color="#7a7974", ls="--", lw=1, label="mean over epoch")
    for name, (a, b) in WINDOWS.items():
        if "hackathon" not in name:
            ax.axvspan(a, b, color="#2a78d6", alpha=0.08)
    ax.set_xlabel("time after image onset (ms)")
    ax.set_ylabel("log(err NZ / err fid)\n(lower = NZ relatively better)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    (L.ROOT / "grant" / "figures").mkdir(exist_ok=True)
    fig.savefig(L.ROOT / "grant" / "figures" / "temporal.png", dpi=180)


if __name__ == "__main__":
    main()
