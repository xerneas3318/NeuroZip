"""Summarize the multi-judge experiment -> tests/results/MULTI_JUDGE.md.

Merges tests/results/MULTI_JUDGE*.json (runs may be split across files by
subject) into MULTI_JUDGE.json. For each judge x tier x view: each NeuroZip
arm's gain over fidelity at that arm's own bitrate (fidelity curve
interpolated in log-bpp per subject), paired across subjects, with a bootstrap
95% CI and an exact sign-flip p. Then the question the experiment asks:
multi-judge gain minus single-judge gain, per judge.

Run:  python tests/summarize_multi.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from summarize_indep import boot_ci, perm_p

R = Path(__file__).resolve().parent / "results"
VIEWS = ("single", "avg80")
JUDGES = {"A_attn": "A: attn (trained through by both NZ arms)",
          "A2_attn": "A2: attn, 2nd seed (multi arm only)",
          "B2_conv": "B2: conv (multi arm only)",
          "B_conv_heldout": "B: conv, held out (never trained through)",
          "C_ridge_heldout": "C: ridge, held out (never trained through)"}
ARMS = ("neurozip_single", "neurozip_multi")


def load():
    runs, cfg = {}, None
    for p in sorted(R.glob("MULTI_JUDGE_*.json")):
        d = json.loads(p.read_text()); runs.update(d.get("subjects", {})); cfg = d["config"]
    merged = R / "MULTI_JUDGE.json"
    if runs:
        merged.write_text(json.dumps({"config": cfg, "subjects": runs}, indent=1))
    else:
        d = json.loads(merged.read_text()); runs, cfg = d["subjects"], d["config"]
    return runs, cfg


def gain(runs, arm, j, v, t, k="top5"):
    subs = sorted(runs); tiers = list(runs[subs[0]]["tiers"])
    out, bz = [], []
    for s in subs:
        T = runs[s]["tiers"]
        pts = sorted((T[u]["fidelity"]["bpp"], T[u]["fidelity"][v][j][k]) for u in tiers)
        b = T[t][arm]["bpp"]
        f = float(np.interp(np.log(b), np.log([q[0] for q in pts]), [q[1] for q in pts]))
        out.append(T[t][arm][v][j][k] - f); bz.append(b)
    return np.array(out), float(np.mean(bz))


def main():
    runs, cfg = load()
    subs = sorted(runs); tiers = list(runs[subs[0]]["tiers"])
    L = ["# Multi-judge training", "",
         f"{len(subs)} subjects, seed {cfg['seed']}. Both NeuroZip arms start from the same fidelity "
         "checkpoint and train the same number of steps; single = task loss through judge A, multi = mean "
         "task loss through A, A2 and B2. B and C never take part in training. Gain = NeuroZip minus "
         "fidelity at the arm's own bitrate (fidelity interpolated in log-bpp). Image top-5, 200-way "
         "(chance 2.5%), in percentage points.", ""]
    for v in VIEWS:
        L += [f"## {v}", "",
              "| judge | tier | single-judge gain [95% CI] | multi-judge gain [95% CI] | multi − single [95% CI] | multi better | p |",
              "|---|---|---|---|---|---|---|"]
        for j, jn in JUDGES.items():
            for t in tiers:
                gs, _ = gain(runs, "neurozip_single", j, v, t)
                gm, _ = gain(runs, "neurozip_multi", j, v, t)
                dd = gm - gs
                L.append(f"| {jn} | {t} | {100 * gs.mean():+.1f} {boot_ci(gs)} | {100 * gm.mean():+.1f} {boot_ci(gm)} | "
                         f"{100 * dd.mean():+.1f} {boot_ci(dd)} | {int((dd > 0).sum())}/{len(dd)} | {perm_p(dd):.3g} |")
        L.append("")
    L += ["## Bitrates (mean over subjects, bits per sample)", "",
          "| tier | fidelity | NeuroZip single | NeuroZip multi |", "|---|---|---|---|"]
    for t in tiers:
        b = {a: np.mean([runs[s]["tiers"][t][a]["bpp"] for s in subs]) for a in ("fidelity",) + ARMS}
        L.append(f"| {t} | {b['fidelity']:.3f} | {b['neurozip_single']:.3f} | {b['neurozip_multi']:.3f} |")
    (R / "MULTI_JUDGE.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
