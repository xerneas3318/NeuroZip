"""Figure: single-trial decodability vs rate for DCT, pure NeuroZip, and the hybrid (10 subjects).

Writes grant/figures/hybrid_rd.png. Means over sub-01..10; DCT = mean of the per-subject DCT grid points
on the Pareto envelope of the subject mean (one curve), pure NZ = exp_rd seed 0, hybrid = exp_hybrid2
cond_rq* (fixed-length RQ residual + post-filter) over DCT bases keep 4 / 8 / 16; each curve is the
Pareto envelope (best value reachable at <= that rate) of its configurations' subject-mean points.
"""
import glob, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import analyze_hybrid as A

RES = Path(__file__).resolve().parent / "results"
SUBS = [f"sub-{i:02d}" for i in range(1, 11)]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COL = {"DCT": "#7a7974", "NeuroZip (learned only)": "#2a78d6",
       "hybrid, fidelity residual": "#1baf7a", "hybrid, NeuroZip residual": "#eb6834"}


def mean_pts(getter, keys):
    out = []
    for k in keys:
        xs = [A.ev(getter(s, k)) for s in SUBS]
        out.append({m: float(np.mean([x[m] for x in xs])) for m in ("bpp", "mse", "nice", "clf")})
    return sorted(out, key=lambda p: p["bpp"])


def main():
    R = {s: json.load(open(RES / "rd" / f"{s}_s0.json")) for s in SUBS}
    H = {s: json.load(open(RES / "hybrid2" / f"{s}.json")) for s in SUBS}
    H8 = {s: json.load(open(RES / "hybrid2_keep8" / f"{s}.json")) for s in SUBS}
    H4 = {s: json.load(open(RES / "hybrid2_keep4" / f"{s}.json")) for s in SUBS}

    def hyb(obj):
        pts = (mean_pts(lambda s, k: H[s][k][obj], ["cond_rq1", "cond_rq2", "cond_rq3", "cond_rq"])
               + mean_pts(lambda s, k: H8[s][k][obj], ["cond_rq1", "cond_rq2", "cond_rq"])
               + mean_pts(lambda s, k: H4[s][k][obj], ["cond_rq1", "cond_rq2"]))
        return sorted(pts, key=lambda p: p["bpp"])
    dct = mean_pts(lambda s, k: R[s]["dct"][k], list(R[SUBS[0]]["dct"]))
    series = {
        "DCT": dct,
        "NeuroZip (learned only)": mean_pts(lambda s, k: R[s]["codecs"][k]["nz"], list(R[SUBS[0]]["codecs"])),
        "hybrid, fidelity residual": hyb("fid"),
        "hybrid, NeuroZip residual": hyb("nz_feat"),
    }
    raw = {"nice": np.mean([R[s]["raw"]["single"]["nice"]["img_top5"] for s in SUBS]),
           "clf": np.mean([R[s]["raw"]["holdout"]["single_unseen"] for s in SUBS])}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (m, lab) in zip(axes, [("nice", "single-trial image retrieval, top-5 (%)\nindependent NICE evaluator"),
                                   ("clf", "held-out classifier, top-1 (%)\nunseen repetitions"),
                                   ("mse", "single-trial MSE (lower is better)")]):
        for name, pts in series.items():
            if name == "DCT" or "hybrid" in name:      # best achievable at <= bpp (hybrid: over DCT bases keep 4/8/16)
                pts = A.envelope(pts, m, m != "mse")
            x = [p["bpp"] for p in pts]; y = [p[m] * (1 if m == "mse" else 100) for p in pts]
            ax.plot(x, y, "-o", color=COL[name], lw=2, ms=4.5, label=name,
                    mec="white", mew=1.2, zorder=3 if "hybrid" in name else 2)
        if m != "mse":
            ax.axhline(100 * raw[m], color=INK2, ls=":", lw=1)
            ax.text(0.62, 100 * raw[m], " uncompressed", color=INK2, fontsize=7.5, va="bottom", ha="right")
        ax.set_xscale("log")
        ax.set_xlim(0.028, 0.7)
        ax.set_xticks([0.05, 0.1, 0.2, 0.5]); ax.set_xticklabels(["0.05\n(320×)", "0.1\n(160×)", "0.2\n(80×)", "0.5\n(32×)"])
        ax.set_xlabel("bits per sample (compression vs fp16)", color=INK2, fontsize=8.5)
        ax.set_ylabel(lab, color=INK2, fontsize=8.5)
        ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=7.5)
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.suptitle("THINGS-EEG, 10 subjects, single trials: DCT base + NeuroZip residual vs DCT and learned-only codecs",
                 color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    out = Path(__file__).resolve().parent / "figures" / "hybrid_rd.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=180, facecolor="#fcfcfb")
    print(out)


if __name__ == "__main__":
    main()
