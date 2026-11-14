"""Summarize tests/results/EMBED_BASELINE.json -> tests/results/EMBED_BASELINE.md.

One row per stored format (raw, judge-A embedding at fp16/int8/binary,
fidelity and NeuroZip codecs per tier): bits per sample, ratio vs fp16 EEG,
target-task retrieval (judge A, 200-way image top-5), and the four held-out
tasks. Mean ± SD across subjects, plus exact paired sign-flip tests for the
comparisons that matter.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent / "results"
HELD = ["session_acc", "alpha_r", "theta_r", "evoked_r"]


def perm_p(d):
    d = np.asarray(d, float)
    flips = np.array(list(itertools.product([1, -1], repeat=len(d))))
    return float((np.abs((flips * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())


def ms(a, scale=1.0, nd=1):
    a = np.asarray(a, float) * scale
    return f"{a.mean():.{nd}f} ± {a.std(ddof=1):.{nd}f}"


def main():
    res = json.loads((R / "EMBED_BASELINE.json").read_text())
    runs = res["subjects"]
    subs = sorted(runs)
    tiers = list(runs[subs[0]]["tiers"])

    def fmt(get):
        return {s: get(runs[s]) for s in subs}

    formats = [("Raw EEG (fp16)", lambda r: {**r["raw"], "bpp": 16.0,
                                             "alpha_r": 1.0, "theta_r": 1.0, "evoked_r": 1.0})]
    for m in ("fp16", "int8", "binary"):
        formats.append((f"Embedding, {m}", lambda r, m=m: r["embedding"][m]))
    for t in tiers:
        formats.append((f"Fidelity codec, {t}", lambda r, t=t: r["tiers"][t]["fidelity"]))
        formats.append((f"NeuroZip, {t}", lambda r, t=t: r["tiers"][t]["neurozip"]))

    L = ["# Embedding baseline and held-out tasks", "",
         f"{len(subs)} subjects, seed {res['config']['seed']}. Target task = CLIP image retrieval "
         "through judge A (the judge NeuroZip trains against), 200-way, single trial. Held-out tasks, "
         "ground truth from the raw single trial: session = which of 4 recording sessions (chance 25%), "
         "decoder trained on raw train epochs (codecs) or on stored train embeddings (embeddings); "
         "alpha / theta / evoked = Pearson r with the raw value (codecs: formula on the reconstruction; "
         "embeddings: ridge trained on train embeddings).", "",
         "| stored format | bits/sample | ratio vs fp16 | target top-5 % | session acc % (own-format decoder) | session acc % (raw-trained decoder) | alpha r | theta r | evoked r |",
         "|---|---|---|---|---|---|---|---|---|"]
    for name, get in formats:
        v = fmt(get)
        bpp = np.mean([v[s]["bpp"] for s in subs])
        rawclf = (ms([v[s]["session_acc_rawclf"] for s in subs], 100)
                  if "session_acc_rawclf" in v[subs[0]] else "–")
        L.append(f"| {name} | {bpp:.3f} | {16 / bpp:.0f}× | "
                 f"{ms([v[s]['retrieval_single']['top5'] for s in subs], 100)} | "
                 f"{ms([v[s]['session_acc'] for s in subs], 100)} | {rawclf} | "
                 + " | ".join(ms([v[s][k] for s in subs], 1, 2) for k in HELD[1:]) + " |")
    L.append("")

    L += ["## Paired comparisons (Δ = first − second, mean ± SD over subjects; wins; exact sign-flip p)", "",
          "| comparison | metric | Δ | wins | p |", "|---|---|---|---|---|"]
    pairs = [("NeuroZip low", "Embedding binary", lambda r: r["tiers"]["low"]["neurozip"], lambda r: r["embedding"]["binary"]),
             ("NeuroZip low", "Embedding fp16", lambda r: r["tiers"]["low"]["neurozip"], lambda r: r["embedding"]["fp16"]),
             ("NeuroZip low", "Fidelity low", lambda r: r["tiers"]["low"]["neurozip"], lambda r: r["tiers"]["low"]["fidelity"]),
             ("NeuroZip high", "Fidelity high", lambda r: r["tiers"]["high"]["neurozip"], lambda r: r["tiers"]["high"]["fidelity"])]
    for an, bn, ga, gb in pairs:
        for k in ["target_top5"] + HELD:
            def val(x):
                return x["retrieval_single"]["top5"] if k == "target_top5" else x[k]
            d = np.array([val(ga(runs[s])) - val(gb(runs[s])) for s in subs])
            sc = 100 if k in ("target_top5", "session_acc") else 1
            L.append(f"| {an} − {bn} | {k} | {ms(d, sc, 2)} | {int((d > 0).sum())}/{len(subs)} | {perm_p(d):.3g} |")
    L.append("")
    (R / "EMBED_BASELINE.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
