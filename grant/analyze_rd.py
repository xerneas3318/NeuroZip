"""WS2 statistics for the RD sweep (grant/results/rd/*.json).

Outputs grant/results/RD_SUMMARY.md + grant/results/rd_summary.json + figures
in grant/figures/.

Statistics
  * Matched-bitrate delta: each NeuroZip point vs the same subject+seed's
    fidelity curve linearly interpolated in log(bpp) at NZ's bpp (only when
    NZ's bpp lies inside the fidelity range -> no extrapolation).
  * Bits saved at equal retrieval (BD-rate style): over the retrieval range
    both curves cover, mean of log2(bpp_fid / bpp_nz) at equal metric value,
    reported as % rate saving = 1 - 2^(-mean).
  * Across subjects: mean, 95% bootstrap CI (10k resamples of subjects),
    paired Wilcoxon signed-rank, count of subjects with positive effect.
    Seeds are averaged within subject first (subject = unit of inference).
  * Spatial permutation test (per subject, per lambda, 10k permutations):
    statistic = mean log(err_nz/err_fid) over the 13 occipito-parietal
    channels minus the mean over the other 50; null = random 13-channel sets.
    Combined across subjects by Fisher's method and a sign test.
  * Temporal: same with the N170 window (150-200 ms post-onset; epochs span
    0..996 ms post-onset at 250 Hz (verified from the release's
    `times` field and the onset of across-concept variance), sample = t_ms/4) vs random 13-sample windows.
"""

from __future__ import annotations

import glob
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent
import os
RD = ROOT / "results" / ("rd" + os.environ.get("RD_TAG", ""))
FIG = ROOT / "figures"
CH_NAMES = ['Fp1','Fp2','AF7','AF3','AFz','AF4','AF8','F7','F5','F3','F1','Fz',
            'F2','F4','F6','F8','FT7','FC5','FC3','FC1','FCz','FC2','FC4','FC6',
            'FT8','T7','C5','C3','C1','Cz','C2','C4','C6','T8','TP7','CP5','CP3',
            'CP1','CPz','CP2','CP4','CP6','TP8','P9','P7','P5','P3','P1','Pz','P2',
            'P4','P6','P8','P10','PO7','PO3','POz','PO4','PO8','O1','Oz','O2','Iz']
VISUAL = {'O1','O2','Oz','Iz','PO7','PO8','PO3','PO4','POz','P7','P8','P9','P10'}
COL = {"fid": "#2a78d6", "nz": "#eb6834", "dct": "#1baf7a", "raw": "#7a7974"}
METRICS = [("single", "attn", "img_top5"), ("single", "nice", "img_top5"),
           ("single", "lin", "img_top5"), ("single", "attn", "txt_top5"),
           ("avg80", "attn", "img_top5"), ("avg80", "nice", "img_top5"),
           ("avg4", "attn", "img_top5"), ("holdout", "single_unseen", None),
           ("holdout", "avg_unseen", None),
           ("avg80_ct", "attn", "img_top5"), ("avg80_ct", "nice", "img_top5"),
           ("avg4_ct", "nice", "img_top5"), ("avg4_ct", "lin", "img_top5")]


def mname(m):
    v, j, k = m
    return f"holdout-clf {j}" if v == "holdout" else f"{v} {j} {k}"


def get(r, m):
    v, j, k = m
    try:
        return r["holdout"][j] if v == "holdout" else r[v][j][k]
    except KeyError:
        return float("nan")


def load():
    runs = defaultdict(dict)
    for f in sorted(glob.glob(str(RD / "*.json"))):
        r = json.load(open(f))
        if "codecs" not in r or len(r["codecs"]) < 3:
            continue
        runs[r["subject"]][r["seed"]] = r
    return runs


def curve(r, kind, m):
    pts = sorted((c[kind]["bpp"], get(c[kind], m)) for c in r["codecs"].values())
    return np.array(pts)


def interp_logx(pts, x):
    lx = np.log(pts[:, 0])
    if not (lx.min() <= math.log(x) <= lx.max()):
        return None
    return float(np.interp(math.log(x), lx, pts[:, 1]))


def rate_saving(fid, nz):
    """Mean log2 rate ratio at equal metric over the overlapping metric range.
    Uses monotone (running-max) envelopes of metric vs log2 bpp."""
    def env(p):
        p = p[np.argsort(p[:, 0])]
        y = np.maximum.accumulate(p[:, 1])
        return np.log2(p[:, 0]), y
    fx, fy = env(fid); zx, zy = env(nz)
    lo, hi = max(fy.min(), zy.min()), min(fy.max(), zy.max())
    if hi - lo < 1e-3:
        return None
    ys = np.linspace(lo, hi, 50)

    def inv(x, y, q):
        # smallest log-rate reaching q (y is nondecreasing)
        i = np.searchsorted(y, q)
        i = min(max(i, 1), len(y) - 1)
        y0, y1 = y[i - 1], y[i]
        if y1 - y0 < 1e-9:
            return x[i]
        return x[i - 1] + (q - y0) / (y1 - y0) * (x[i] - x[i - 1])
    d = np.mean([inv(fx, fy, q) - inv(zx, zy, q) for q in ys])
    return float(d)


def dct_envelope(r, m):
    pts = sorted((v["bpp"], get(v, m)) for v in r["dct"].values())
    env, best = [], -1
    for b, y in pts:
        best = max(best, y)
        env.append((b, best))
    return np.array(env)


def first_reach(env, y):
    """Smallest bpp at which the envelope reaches y (log-linear interpolation)."""
    for i, (b, v) in enumerate(env):
        if v >= y:
            if i == 0:
                return float(b)
            b0, v0 = env[i - 1]
            if v - v0 < 1e-9:
                return float(b)
            f = (y - v0) / (v - v0)
            return float(math.exp(math.log(b0) + f * (math.log(b) - math.log(b0))))
    return None


def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    b = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def summarize_effect(vals):
    vals = np.asarray([v for v in vals if v is not None and not np.isnan(v)])
    if len(vals) < 2:
        return None
    lo, hi = boot_ci(vals)
    try:
        p = float(stats.wilcoxon(vals).pvalue)
    except ValueError:
        p = float("nan")
    return {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1)), "ci95": [lo, hi],
            "n": int(len(vals)), "n_pos": int((vals > 0).sum()), "p_wilcoxon": p,
            "p_ttest": float(stats.ttest_1samp(vals, 0).pvalue)}


def perm_test(err_nz, err_fid, idx_set, n_perm=10000, seed=0):
    lr = np.log(np.asarray(err_nz) / np.asarray(err_fid))
    n, k = len(lr), len(idx_set)
    mask = np.zeros(n, bool); mask[list(idx_set)] = True
    obs = lr[mask].mean() - lr[~mask].mean()
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        s = rng.choice(n, k, replace=False)
        m = np.zeros(n, bool); m[s] = True
        null[i] = lr[m].mean() - lr[~m].mean()
    p = (1 + (null <= obs).sum()) / (n_perm + 1)       # one-sided: NZ relatively better
    return float(obs), float(p)


def perm_window(err_nz, err_fid, lo, hi, n_perm=10000, seed=0):
    lr = np.log(np.asarray(err_nz) / np.asarray(err_fid))
    w = hi - lo
    obs = lr[lo:hi].mean() - np.delete(lr, np.arange(lo, hi)).mean()
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(lr) - w, n_perm)
    null = np.array([lr[s:s + w].mean() - np.delete(lr, np.arange(s, s + w)).mean() for s in starts])
    return float(obs), float((1 + (null <= obs).sum()) / (n_perm + 1))


def main():
    runs = load()
    subs = sorted(runs)
    out = {"subjects": subs, "seeds": {s: sorted(runs[s]) for s in subs}}
    md = ["# WS1+WS2: rate-retrieval sweep across THINGS-EEG subjects", ""]
    md.append(f"Subjects: {len(subs)} ({', '.join(subs)}); seeds per subject: "
              + ", ".join(f"{s}:{len(runs[s])}" for s in subs) + ".")
    r0 = runs[subs[0]][min(runs[subs[0]])]
    from collections import Counter
    cnt = Counter(l for s in subs for r in runs[s].values() for l in r["codecs"])
    lams = sorted([l for l, c in cnt.items() if c >= max(2, len(subs) // 2)], key=float, reverse=True)
    md.append(f"Rate grid lambda_rate = {lams}; protocol: fidelity warm start, then "
              f"branch into fidelity-continued vs NeuroZip (task loss through the frozen "
              f"attention judge), same init and steps. bpp = modeled bits per stored "
              f"single-trial sample; ratio = 16 / bpp vs fp16.")
    md.append("")

    # ---- ceiling ---------------------------------------------------------- #
    md.append("## Uncompressed ceiling (mean ± sd over subjects)")
    md.append("")
    md.append("| evaluator | single img top5 | avg80 img top5 | avg80 img top1 |")
    md.append("|---|---|---|---|")
    for j in ("attn", "nice", "lin"):
        s1 = [np.mean([runs[s][k]["raw"]["single"][j]["img_top5"] for k in runs[s]]) for s in subs]
        a5 = [np.mean([runs[s][k]["raw"]["avg80"][j]["img_top5"] for k in runs[s]]) for s in subs]
        a1 = [np.mean([runs[s][k]["raw"]["avg80"][j]["img_top1"] for k in runs[s]]) for s in subs]
        md.append(f"| {j} | {100*np.mean(s1):.1f} ± {100*np.std(s1):.1f} | {100*np.mean(a5):.1f} ± "
                  f"{100*np.std(a5):.1f} | {100*np.mean(a1):.1f} ± {100*np.std(a1):.1f} |")
    hs = [np.mean([runs[s][k]["raw"]["holdout"]["single_unseen"] for k in runs[s]]) for s in subs]
    ha = [np.mean([runs[s][k]["raw"]["holdout"]["avg_unseen"] for k in runs[s]]) for s in subs]
    md.append(f"| held-out classifier (top1, 200-way) | {100*np.mean(hs):.1f} ± {100*np.std(hs):.1f} "
              f"| {100*np.mean(ha):.1f} ± {100*np.std(ha):.1f} (avg of 20 unseen reps) | |")
    md.append("")
    md.append("Chance: top5 2.5%, top1 0.5%. attn = training judge; nice/lin/classifier are "
              "independent evaluators (different architecture and seed, never in a codec loss).")
    md.append("")

    # ---- matched-bitrate deltas per lambda ------------------------------- #
    md.append("## Matched bitrate: NeuroZip minus fidelity (percentage points)")
    md.append("")
    md.append("Fidelity interpolated in log-bpp at NeuroZip's bpp, per subject (seeds averaged). "
              "CI = 95% bootstrap over subjects; p = Wilcoxon signed-rank; wins = subjects with Δ>0.")
    md.append("")
    md.append("| lambda | NZ bpp | ratio | metric | fidelity | NeuroZip | Δ (95% CI) | wins | p |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    out["matched"] = {}
    for lam in lams:
        for m in METRICS:
            deltas, fv, zv, bp = [], [], [], []
            for s in subs:
                ds, fs, zs, bs = [], [], [], []
                for k, r in runs[s].items():
                    if lam not in r["codecs"]:
                        continue
                    nz = r["codecs"][lam]["nz"]
                    f = interp_logx(curve(r, "fid", m), nz["bpp"])
                    if f is None:
                        continue
                    if math.isnan(get(nz, m)) or math.isnan(f):
                        continue
                    ds.append(get(nz, m) - f); fs.append(f); zs.append(get(nz, m)); bs.append(nz["bpp"])
                if ds:
                    deltas.append(np.mean(ds)); fv.append(np.mean(fs)); zv.append(np.mean(zs)); bp.append(np.mean(bs))
            e = summarize_effect(deltas)
            if e is None:
                continue
            out["matched"][f"{lam}|{mname(m)}"] = {**e, "fid": float(np.mean(fv)), "nz": float(np.mean(zv)),
                                                    "bpp": float(np.mean(bp))}
            if m in (("single", "attn", "img_top5"), ("single", "nice", "img_top5"), ("single", "lin", "img_top5"),
                     ("holdout", "single_unseen", None), ("avg80", "attn", "img_top5"), ("single", "attn", "txt_top5"),
                     ("avg80_ct", "nice", "img_top5"), ("avg4_ct", "nice", "img_top5")):
                md.append(f"| {lam} | {np.mean(bp):.3f} | {16/np.mean(bp):.0f}× | {mname(m)} | {100*np.mean(fv):.1f} | "
                          f"{100*np.mean(zv):.1f} | {100*e['mean']:+.1f} ({100*e['ci95'][0]:+.1f}, {100*e['ci95'][1]:+.1f}) | "
                          f"{e['n_pos']}/{e['n']} | {e['p_wilcoxon']:.2g} |")
    md.append("")

    # ---- rate savings ----------------------------------------------------- #
    md.append("## Bits saved at equal retrieval (BD-rate style)")
    md.append("")
    md.append("Mean over the shared metric range of log2(bpp_fidelity / bpp_NeuroZip) at equal metric; "
              "saving = 1 − 2^−Δ. Positive = NeuroZip needs fewer bits for the same retrieval.")
    md.append("")
    md.append("| metric | mean log2 ratio (95% CI) | rate saving | subjects + | p |")
    md.append("|---|---|---|---|---|")
    out["rate_saving"] = {}
    for m in METRICS:
        vals = []
        for s in subs:
            v = [rate_saving(curve(r, "fid", m), curve(r, "nz", m)) for r in runs[s].values()]
            v = [x for x in v if x is not None]
            if v:
                vals.append(np.mean(v))
        e = summarize_effect(vals)
        if e is None:
            continue
        out["rate_saving"][mname(m)] = e
        md.append(f"| {mname(m)} | {e['mean']:.2f} ({e['ci95'][0]:.2f}, {e['ci95'][1]:.2f}) | "
                  f"{100*(1-2**-e['mean']):.0f}% | {e['n_pos']}/{e['n']} | {e['p_wilcoxon']:.2g} |")
    md.append("")

    # ---- NeuroZip vs the classical DCT codec ---------------------------- #
    md.append("## NeuroZip vs classical DCT transform coding")
    md.append("")
    md.append("DCT curve = Pareto envelope over the (kept coefficients x step) grid: best metric "
              "achievable at <= each rate. Matched: DCT envelope interpolated in log-bpp at NZ's bpp. "
              "Bits saved: log2(bpp_DCT / bpp_NZ) at equal metric over the shared range.")
    md.append("")
    md.append("| metric | NZ bpp | DCT @ NZ bpp | NeuroZip | Δ (95% CI) | wins | p | DCT bits needed for NZ's score (× NZ bpp) |")
    md.append("|---|---|---|---|---|---|---|---|")
    out["vs_dct"] = {}
    for m in METRICS[:4] + [METRICS[7]] + METRICS[9:]:
        for lam in lams[:3]:
            ds, dv, zv, bp, mult = [], [], [], [], []
            for sbj in subs:
                a, b_, c, e_, mm = [], [], [], [], []
                for r in runs[sbj].values():
                    if lam not in r["codecs"] or not r.get("dct"):
                        continue
                    env = dct_envelope(r, m)
                    nz = r["codecs"][lam]["nz"]
                    v = interp_logx(env, nz["bpp"])
                    if v is None or math.isnan(v) or math.isnan(get(nz, m)):
                        continue
                    a.append(get(nz, m) - v); b_.append(v); c.append(get(nz, m)); e_.append(nz["bpp"])
                    need = first_reach(env, get(nz, m))
                    mm.append(need / nz["bpp"] if need else np.nan)
                if a:
                    ds.append(np.mean(a)); dv.append(np.mean(b_)); zv.append(np.mean(c)); bp.append(np.mean(e_))
                    mult.append(np.nanmean(mm) if not np.all(np.isnan(mm)) else np.nan)
            e = summarize_effect(ds)
            if e is None:
                continue
            reach = [x for x in mult if not np.isnan(x)]
            rs = f"{np.mean(reach):.1f}× ({len(reach)}/{len(mult)} subj reach)" if reach else "never reached"
            out["vs_dct"][f"{lam}|{mname(m)}"] = {**e, "dct": float(np.mean(dv)), "nz": float(np.mean(zv)),
                                                   "bpp": float(np.mean(bp)), "dct_bits_multiple": reach}
            md.append(f"| {mname(m)} | {np.mean(bp):.3f} | {100*np.mean(dv):.1f} | {100*np.mean(zv):.1f} | "
                      f"{100*e['mean']:+.1f} ({100*e['ci95'][0]:+.1f}, {100*e['ci95'][1]:+.1f}) | {e['n_pos']}/{e['n']} | "
                      f"{e['p_wilcoxon']:.2g} | {rs} |")
    md.append("")

    # ---- best fidelity anywhere vs NZ ------------------------------------ #
    md.append("## Does fidelity ever catch up? (max over the whole fidelity sweep vs NZ's cheapest point)")
    md.append("")
    md.append("| metric | NZ @ lowest rate (bpp) | best fidelity at any rate (its bpp) | best DCT (its bpp) | subjects NZ-low ≥ fid-best |")
    md.append("|---|---|---|---|---|")
    for m in METRICS[:3] + [METRICS[7]]:
        zl, zb, fb, fbb, db, dbb, wins = [], [], [], [], [], [], 0
        for s in subs:
            a, b_, c, cb, e_, eb = [], [], [], [], [], []
            for r in runs[s].values():
                z = curve(r, "nz", m); f = curve(r, "fid", m)
                a.append(z[0, 1]); b_.append(z[0, 0])
                i = f[:, 1].argmax(); c.append(f[i, 1]); cb.append(f[i, 0])
                dd = [(v["bpp"], get(v, m)) for v in r.get("dct", {}).values()]
                if dd:
                    dd = max(dd, key=lambda t: t[1]); e_.append(dd[1]); eb.append(dd[0])
            zl.append(np.mean(a)); zb.append(np.mean(b_)); fb.append(np.mean(c)); fbb.append(np.mean(cb))
            if e_:
                db.append(np.mean(e_)); dbb.append(np.mean(eb))
            wins += np.mean(a) >= np.mean(c)
        md.append(f"| {mname(m)} | {100*np.mean(zl):.1f} ({np.mean(zb):.3f}) | {100*np.mean(fb):.1f} "
                  f"({np.mean(fbb):.3f}) | {100*np.mean(db) if db else float('nan'):.1f} ({np.mean(dbb) if dbb else float('nan'):.3f}) | {wins}/{len(subs)} |")
    md.append("")

    # ---- reconstruction cost --------------------------------------------- #
    md.append("## Reconstruction cost (single-trial MSE on z-scored EEG, R² = 1 − MSE/var)")
    md.append("")
    md.append("| lambda | fid bpp | NZ bpp | fid MSE | NZ MSE | NZ/fid MSE | fid R² | NZ R² |")
    md.append("|---|---|---|---|---|---|---|---|")
    for lam in lams:
        rows = defaultdict(list)
        for s in subs:
            for r in runs[s].values():
                if lam in r["codecs"]:
                    c = r["codecs"][lam]
                    rows["fb"].append(c["fid"]["bpp"]); rows["zb"].append(c["nz"]["bpp"])
                    rows["fm"].append(c["fid"]["single"]["mse"]); rows["zm"].append(c["nz"]["single"]["mse"])
                    rows["fr"].append(c["fid"]["single"]["var_explained"]); rows["zr"].append(c["nz"]["single"]["var_explained"])
        md.append(f"| {lam} | {np.mean(rows['fb']):.3f} | {np.mean(rows['zb']):.3f} | {np.mean(rows['fm']):.3f} | "
                  f"{np.mean(rows['zm']):.3f} | {np.mean(rows['zm'])/np.mean(rows['fm']):.3f} | "
                  f"{np.mean(rows['fr']):.3f} | {np.mean(rows['zr']):.3f} |")
    md.append("")

    # ---- permutation tests ------------------------------------------------ #
    vis = [CH_NAMES.index(c) for c in VISUAL]
    md.append("## Where is the preserved signal? (10,000-permutation tests per subject)")
    md.append("")
    md.append("Statistic: mean log(err_NZ / err_fid) on the set minus on the rest (negative = NeuroZip "
              "reconstructs the set relatively better). Spatial set = 13 occipito-parietal channels; "
              "temporal set = N170 window 150–200 ms. One-sided p vs random sets of equal size. "
              "Combined across subjects with Fisher's method.")
    md.append("")
    md.append("| lambda | view | spatial stat (mean) | subjects p<0.05 | Fisher p | N170 stat | subjects p<0.05 | Fisher p |")
    md.append("|---|---|---|---|---|---|---|---|")
    out["perm"] = {}
    for lam in lams:
        for view in ("avg80", "single"):
            sp, spp, tp, tpp = [], [], [], []
            for s in subs:
                r = runs[s][min(runs[s])]
                if lam not in r["codecs"]:
                    continue
                c = r["codecs"][lam]
                o, p = perm_test(c["nz"][f"err_ch_{view}"], c["fid"][f"err_ch_{view}"], vis)
                sp.append(o); spp.append(p)
                if view == "avg80":
                    o, p = perm_window(c["nz"]["err_t_avg80"], c["fid"]["err_t_avg80"], 150 // 4, 200 // 4)
                    tp.append(o); tpp.append(p)
            if not sp:
                continue
            fisher = float(stats.combine_pvalues(spp).pvalue)
            row = f"| {lam} | {view} | {np.mean(sp):+.3f} | {sum(p < .05 for p in spp)}/{len(spp)} | {fisher:.2g} |"
            if tp:
                ft = float(stats.combine_pvalues(tpp).pvalue)
                row += f" {np.mean(tp):+.3f} | {sum(p < .05 for p in tpp)}/{len(tpp)} | {ft:.2g} |"
                out["perm"][f"{lam}|time"] = {"stat": tp, "p": tpp, "fisher": ft}
            else:
                row += " | | |"
            out["perm"][f"{lam}|{view}|space"] = {"stat": sp, "p": spp, "fisher": fisher}
            md.append(row)
    md.append("")

    (ROOT / "results" / f"RD_SUMMARY{os.environ.get('RD_TAG', '')}.md").write_text("\n".join(md))
    (ROOT / "results" / f"rd_summary{os.environ.get('RD_TAG', '')}.json").write_text(json.dumps(out, indent=1))
    figures(runs, subs)
    print("\n".join(md))


def figures(runs, subs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#888", "axes.grid": True, "grid.color": "#e6e6e3",
                         "grid.linewidth": 0.6, "figure.facecolor": "white"})
    panels = [(("single", "attn", "img_top5"), "Training judge", "top-5 (%)"),
              (("single", "nice", "img_top5"), "Independent: NICE decoder", "top-5 (%)"),
              (("single", "lin", "img_top5"), "Independent: linear decoder", "top-5 (%)"),
              (("holdout", "single_unseen", None), "Independent: held-out classifier", "top-1 (%)")]
    grid = np.exp(np.linspace(np.log(0.04), np.log(0.6), 40))
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    for ax, (m, title, yl) in zip(axes, panels):
        for kind in ("fid", "nz"):
            per = []
            for s in subs:
                ys = []
                for r in runs[s].values():
                    c = curve(r, kind, m)
                    ys.append([interp_logx(c, g) if interp_logx(c, g) is not None else np.nan for g in grid])
                per.append(np.nanmean(ys, 0))
            P = 100 * np.array(per)
            ok = np.sum(~np.isnan(P), 0) == len(subs)
            mu = np.nanmean(P, 0); se = np.nanstd(P, 0, ddof=1) / np.sqrt(np.sum(~np.isnan(P), 0))
            ax.plot(grid[ok], mu[ok], color=COL[kind], lw=2, label="NeuroZip" if kind == "nz" else "fidelity codec (same arch.)")
            ax.fill_between(grid[ok], (mu - 1.96 * se)[ok], (mu + 1.96 * se)[ok], color=COL[kind], alpha=0.15, lw=0)
        per = []
        for s in subs:
            ys = [[interp_logx(dct_envelope(r, m), g) if interp_logx(dct_envelope(r, m), g) is not None else np.nan
                   for g in grid] for r in runs[s].values() if r.get("dct")]
            if ys:
                per.append(np.nanmean(ys, 0))
        if per:
            P = 100 * np.array(per); mu = np.nanmean(P, 0)
            ok = np.sum(~np.isnan(P), 0) == len(per)
            ax.plot(grid[ok], mu[ok], color=COL["dct"], lw=2, ls="-", label="DCT transform codec (best of grid)")
        raw = np.mean([get(r["raw"], m) for s in subs for r in runs[s].values()])
        ax.axhline(100 * raw, color=COL["raw"], ls="--", lw=1, label="uncompressed EEG")
        ax.set_xscale("log"); ax.set_xlim(0.04, 0.6)
        ax.set_xticks([0.05, 0.1, 0.2, 0.4]); ax.set_xticklabels(["0.05\n(320×)", "0.1\n(160×)", "0.2\n(80×)", "0.4\n(40×)"])
        ax.set_title(title, fontsize=9.5, loc="left")
        ax.set_ylabel(yl); ax.set_xlabel("bits per sample (ratio vs fp16)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Single-trial THINGS-EEG retrieval vs bitrate ({len(subs)} subjects, mean ± 95% CI over subjects)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(FIG / f"rd_curves{os.environ.get('RD_TAG', '')}.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
