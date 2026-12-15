"""Summarize tests/results/INDEP_JUDGE.json -> tests/results/INDEP_JUDGE.md.

Per judge x tier x view: image top-1/top-5 (200-way) for fidelity at NeuroZip's
bitrate (each subject's fidelity curve interpolated in log-bpp, as in
summarize_subjects.py) vs NeuroZip, paired across subjects. p is an exact
two-sided sign-flip permutation test on the paired deltas (no scipy needed);
95% CI is a percentile bootstrap of the mean delta over subjects (10,000
resamples). Extra seeds (INDEP_JUDGE_seed<k>.json) get an "across seeds" table:
per subject, the delta averaged over seeds, then the same stats.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent / "results"
VIEWS = ("avg80", "single")
JUDGES = {"A_attn_circular": "A: attn (codec's own judge — circular)",
          "B_conv_indep": "B: conv, different arch+seed (independent)",
          "C_ridge_indep": "C: ridge, linear (independent)"}


def perm_p(d):
    d = np.asarray(d, float)
    obs = abs(d.mean())
    flips = np.array(list(itertools.product([1, -1], repeat=len(d))))
    return float((np.abs((flips * d).mean(1)) >= obs - 1e-12).mean())


def boot_ci(d, n=10_000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), size=(n, len(d)))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return f"[{100 * lo:+.1f}, {100 * hi:+.1f}]"


def deltas(runs, j, v, t, k):
    """Per-subject (fidelity @ NZ bpp, NZ, NZ bpp), fidelity interpolated in log-bpp."""
    subs = sorted(runs)
    tiers = list(runs[subs[0]]["tiers"])
    fi, zz, bz = [], [], []
    for s in subs:
        pts = sorted((runs[s]["tiers"][u]["fidelity"]["bpp"],
                      runs[s]["tiers"][u]["fidelity"][v][j][k]) for u in tiers)
        b = runs[s]["tiers"][t]["neurozip"]["bpp"]
        fi.append(float(np.interp(np.log(b), np.log([q[0] for q in pts]), [q[1] for q in pts])))
        zz.append(runs[s]["tiers"][t]["neurozip"][v][j][k]); bz.append(b)
    return np.array(fi), np.array(zz), np.array(bz)


def ms(a):
    a = np.asarray(a) * 100
    return f"{a.mean():.1f} ± {a.std(ddof=1):.1f}"


def main():
    res = json.loads((R / "INDEP_JUDGE.json").read_text())
    runs = res["subjects"]
    subs = sorted(runs)
    tiers = list(runs[subs[0]]["tiers"])
    L = ["# Independent, stimulus-disjoint judges (repeated-stimulus-confound control)", "",
         f"{len(subs)} subjects, seed {res['config']['seed']}. Judges B and C are trained on the "
         "16,540 train images only, never see a codec, and are scored zero-shot on the 200 unseen "
         "test images, so they are neither circular nor stimulus-confounded (arXiv 2508.00531). "
         "Fidelity is interpolated at NeuroZip's bpp per subject. p: exact paired sign-flip test.", ""]
    for k in ("top1", "top5"):
        L += [f"## Image {k} (chance {0.5 if k == 'top1' else 2.5}%)", "",
              "| judge | view | raw ceiling | tier | NZ bpp | fidelity @ NZ bpp | NeuroZip | Δ | 95% CI of Δ | NZ/fid | NZ wins | p |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for j, jn in JUDGES.items():
            for v in VIEWS:
                ceil = ms([runs[s]["ceiling_raw"][v][j][k] for s in subs])
                for t in tiers:
                    fi, zz, bz = deltas(runs, j, v, t, k)
                    dl = zz - fi
                    L.append(f"| {jn} | {v} | {ceil} | {t} | {np.mean(bz):.3f} | {ms(fi)} | {ms(zz)} | "
                             f"{ms(dl)} | {boot_ci(dl)} | {zz.mean() / max(fi.mean(), 1e-9):.2f}× | "
                             f"{int((dl > 0).sum())}/{len(subs)} | {perm_p(dl):.3g} |")
        L.append("")
    extra = sorted(R.glob("INDEP_JUDGE_seed*.json"))
    if extra:
        allruns = [runs] + [json.loads(p.read_text())["subjects"] for p in extra]
        common = sorted(set.intersection(*(set(r) for r in allruns)))
        allruns = [{s: r[s] for s in common} for r in allruns]
        L += [f"## Across seeds: single-trial image top-5 ({len(allruns)} seeds, {len(common)} subjects)", "",
              "Per subject, Δ (NeuroZip − fidelity @ NZ bpp) averaged over seeds, then paired across subjects.", "",
              "| judge | tier | Δ per seed (mean over subjects) | Δ seed-averaged | 95% CI | NZ wins | p |",
              "|---|---|---|---|---|---|---|"]
        for j, jn in JUDGES.items():
            for t in tiers:
                per_seed = [(lambda f, z, _: z - f)(*deltas(r, j, "single", t, "top5")) for r in allruns]
                dl = np.mean(per_seed, axis=0)
                L.append(f"| {jn} | {t} | " + ", ".join(f"{100 * d.mean():+.1f}" for d in per_seed)
                         + f" | {100 * dl.mean():+.1f} | {boot_ci(dl)} | {int((dl > 0).sum())}/{len(dl)} | {perm_p(dl):.3g} |")
        L.append("")
    (R / "INDEP_JUDGE.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
