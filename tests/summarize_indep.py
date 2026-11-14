"""Summarize tests/results/INDEP_JUDGE.json -> tests/results/INDEP_JUDGE.md.

Per judge x tier x view: image top-1/top-5 (200-way) for fidelity at NeuroZip's
bitrate (each subject's fidelity curve interpolated in log-bpp, as in
summarize_subjects.py) vs NeuroZip, paired across subjects. p is an exact
two-sided sign-flip permutation test on the paired deltas (no scipy needed).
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
              "| judge | view | raw ceiling | tier | NZ bpp | fidelity @ NZ bpp | NeuroZip | Δ | NZ/fid | NZ wins | p |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for j, jn in JUDGES.items():
            for v in VIEWS:
                ceil = ms([runs[s]["ceiling_raw"][v][j][k] for s in subs])
                for t in tiers:
                    fi, zz, bz = [], [], []
                    for s in subs:
                        pts = sorted((runs[s]["tiers"][u]["fidelity"]["bpp"],
                                      runs[s]["tiers"][u]["fidelity"][v][j][k]) for u in tiers)
                        b = runs[s]["tiers"][t]["neurozip"]["bpp"]
                        fi.append(float(np.interp(np.log(b), np.log([q[0] for q in pts]),
                                                  [q[1] for q in pts])))
                        zz.append(runs[s]["tiers"][t]["neurozip"][v][j][k]); bz.append(b)
                    fi, zz = np.array(fi), np.array(zz)
                    dl = zz - fi
                    L.append(f"| {jn} | {v} | {ceil} | {t} | {np.mean(bz):.3f} | {ms(fi)} | {ms(zz)} | "
                             f"{ms(dl)} | {zz.mean() / max(fi.mean(), 1e-9):.2f}× | "
                             f"{int((dl > 0).sum())}/{len(subs)} | {perm_p(dl):.3g} |")
        L.append("")
    (R / "INDEP_JUDGE.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
