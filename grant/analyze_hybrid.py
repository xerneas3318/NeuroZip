"""Summaries for exp_hybrid (DCT base + learned residual) and exp_vq (VQ vs RQ, all subjects present).

Hybrid: compares at matched rate against the DCT envelope and the pure learned codecs (exp_rd seed 0)
on the same subjects. VQ: per-subject paired comparisons (RQ vs VQ at matched bits; nz vs fid).
"""
import glob, json
from pathlib import Path
import numpy as np
from scipy import stats

RES = Path(__file__).resolve().parent / "results"


def ev(r):
    s = r["single"]
    return dict(bpp=r.get("bpp", r.get("bpp_fixed")), mse=s["mse"], nice=s["nice"]["img_top5"],
                lin=s["lin"]["img_top5"], clf=r["holdout"]["single_unseen"])


def interp(pts, b, key, clamp=False):
    """Linear interpolation of metric vs log-bpp along a curve (sorted by bpp); nan outside."""
    pts = sorted(pts, key=lambda p: p["bpp"])
    xs = np.log([p["bpp"] for p in pts]); ys = [p[key] for p in pts]
    lb = np.log(b)
    if not clamp and (lb < xs[0] or lb > xs[-1]):
        return float("nan")
    return float(np.interp(lb, xs, ys))


def envelope(pts, key, higher=True):
    """Pareto envelope: best metric achievable at <= bpp."""
    pts = sorted(pts, key=lambda p: p["bpp"]); out, best = [], None
    for p in pts:
        v = p[key]
        if best is None or (v > best if higher else v < best):
            best = v; out.append(p)
    return out


def hybrid(md):
    fs = sorted(glob.glob(str(RES / "hybrid" / "*.json")))
    if not fs:
        return
    subs = [Path(f).stem for f in fs]
    H = {s: json.load(open(f)) for s, f in zip(subs, fs)}
    R = {s: json.load(open(RES / "rd" / f"{s}_s0.json")) for s in subs}
    md += ["# Hybrid backbone: DCT base layer + learned residual layer", "",
           f"Subjects: {', '.join(subs)} (single trial, mean). Rate = DCT base entropy + residual modeled rate.", "",
           "| variant | bpp | MSE | NICE@5 | lin@5 | clf@1 |", "|---|---|---|---|---|---|"]
    keys = [k for k in H[subs[0]] if k.startswith("dct")]
    rows = {}
    for bk in keys:
        for lk in H[subs[0]][bk]:
            objs = ["base"] if lk == "base" else list(H[subs[0]][bk][lk])
            for o in objs:
                v = [ev(H[s][bk]["base"] if lk == "base" else H[s][bk][lk][o]) for s in subs
                     if (lk == "base" or (lk in H[s][bk] and o in H[s][bk][lk]))]
                if len(v) < len(subs):
                    continue
                name = f"{bk} only" if lk == "base" else f"{bk} + residual λ={lk} {o}"
                m = {k: np.mean([x[k] for x in v]) for k in v[0]}
                rows[name] = (m, v)
                md.append(f"| {name} | {m['bpp']:.3f} | {m['mse']:.3f} | {100*m['nice']:.1f} | {100*m['lin']:.1f} | {100*m['clf']:.1f} |")
    for lab, kind in [("pure learned fid (exp_rd)", "fid"), ("pure learned nz (exp_rd)", "nz")]:
        for lam in R[subs[0]]["codecs"]:
            v = [ev(R[s]["codecs"][lam][kind]) for s in subs]
            m = {k: np.mean([x[k] for x in v]) for k in v[0]}
            md.append(f"| {lab} λ={lam} | {m['bpp']:.3f} | {m['mse']:.3f} | {100*m['nice']:.1f} | {100*m['lin']:.1f} | {100*m['clf']:.1f} |")
    md += ["", "Per-subject matched-rate deltas (hybrid minus interpolated curve at the hybrid's own bpp; "
           "DCT = Pareto envelope of the 10-point DCT grid; nz = pure learned NZ curve, held at its last point above 0.24 bpp, where it is flat):", "",
           "| hybrid point | ΔMSE vs DCT | ΔNICE vs DCT | Δclf vs DCT | ΔMSE vs pure nz | ΔNICE vs pure nz | Δclf vs pure nz |",
           "|---|---|---|---|---|---|---|"]
    for name, (m, v) in rows.items():
        if "only" in name:
            continue
        d = {k: [] for k in ("mse_d", "nice_d", "clf_d", "mse_n", "nice_n", "clf_n")}
        for s, x in zip(subs, v):
            dpts = [ev(r) for r in R[s]["dct"].values()]
            npts = [ev(R[s]["codecs"][l]["nz"]) for l in R[s]["codecs"]]
            d["mse_d"].append(x["mse"] - interp(envelope(dpts, "mse", False), x["bpp"], "mse"))
            d["nice_d"].append(x["nice"] - interp(envelope(dpts, "nice"), x["bpp"], "nice"))
            d["clf_d"].append(x["clf"] - interp(envelope(dpts, "clf"), x["bpp"], "clf"))
            d["mse_n"].append(x["mse"] - interp(npts, x["bpp"], "mse", clamp=True))
            d["nice_n"].append(x["nice"] - interp(npts, x["bpp"], "nice", clamp=True))
            d["clf_n"].append(x["clf"] - interp(npts, x["bpp"], "clf", clamp=True))
        f = lambda a, sc=100: (f"{sc*np.nanmean(a):+.1f}" if sc == 100 else f"{np.nanmean(a):+.3f}") + \
            f" ({sum(np.array(a) > 0 if sc == 100 else np.array(a) < 0)}/{sum(~np.isnan(a))})"
        md.append(f"| {name} | {f(d['mse_d'],1)} | {f(d['nice_d'])} | {f(d['clf_d'])} | {f(d['mse_n'],1)} | {f(d['nice_n'])} | {f(d['clf_n'])} |")
    md.append("\n(n/N = subjects where the hybrid is better: lower MSE, higher NICE/clf.)\n")


def vq(md):
    fs = sorted(glob.glob(str(RES / "vq" / "*.json")))
    if not fs:
        return
    V = {Path(f).stem: json.load(open(f)) for f in fs}
    cfgs = ["VQ K256", "RQ 16x2", "VQ K4096", "RQ 16x3", "RQ 256x4"]
    subs = [s for s in V if all(c in V[s] and len(V[s][c]) == 3 for c in cfgs)]
    md += ["# VQ-VAE vs RQ-VAE, all subjects with the 5 shared configs", "", f"n = {len(subs)}: {', '.join(subs)}", "",
           "| config | objective | bpp (fixed) | MSE | NICE@5 | lin@5 | clf@1 |", "|---|---|---|---|---|---|---|"]
    for c in cfgs:
        for o in ("fid", "nz", "nz_feat"):
            v = [ev(V[s][c][o]) for s in subs]
            m = {k: np.mean([x[k] for x in v]) for k in v[0]}
            md.append(f"| {c} | {o} | {m['bpp']:.4f} | {m['mse']:.3f} | {100*m['nice']:.1f} | {100*m['lin']:.1f} | {100*m['clf']:.1f} |")
    md += ["", "Paired tests (Wilcoxon signed-rank over subjects, two-sided):", "",
           "| comparison | objective | ΔNICE | Δlin | Δclf | NICE wins | p (NICE) |", "|---|---|---|---|---|---|---|"]
    pairs = [("RQ 16x2", "VQ K256"), ("RQ 16x3", "VQ K4096")]
    for a, b in pairs:
        for o in ("nz", "nz_feat", "fid"):
            da = {k: np.array([ev(V[s][a][o])[k] - ev(V[s][b][o])[k] for s in subs]) for k in ("nice", "lin", "clf")}
            p = stats.wilcoxon(da["nice"]).pvalue if np.any(da["nice"] != 0) else 1.0
            md.append(f"| {a} − {b} | {o} | {100*da['nice'].mean():+.1f} | {100*da['lin'].mean():+.1f} | "
                      f"{100*da['clf'].mean():+.1f} | {(da['nice'] > 0).sum()}/{len(subs)} | {p:.3f} |")
    for c in cfgs:
        for o in ("nz", "nz_feat"):
            da = {k: np.array([ev(V[s][c][o])[k] - ev(V[s][c]["fid"])[k] for s in subs]) for k in ("nice", "lin", "clf")}
            p = stats.wilcoxon(da["nice"]).pvalue
            md.append(f"| {o} − fid | {c} | {100*da['nice'].mean():+.1f} | {100*da['lin'].mean():+.1f} | "
                      f"{100*da['clf'].mean():+.1f} | {(da['nice'] > 0).sum()}/{len(subs)} | {p:.3f} |")
    md.append("")


def main():
    md = []
    hybrid(md); vq(md)
    (RES / "HYBRID_VQ_SUMMARY.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
