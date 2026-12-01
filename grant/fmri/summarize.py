"""Matched-bitrate summary of grant/results/fmri/*.json -> stdout markdown tables.

For every NeuroZip (nz) point, the fidelity curve (fid points of the same
subject/seed, linear in log-bpp) is interpolated at the nz bpp; points outside
the fidelity bpp range are skipped. Deltas = nz - fid@matched bpp.
usage: python grant/fmri/summarize.py [results_dir]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

RES = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results" / "fmri"
METRICS = [("single", "mlp", "top5"), ("single", "ridge", "top5"), ("single", "lin", "top5"),
           ("single", "ridge", "top1"), ("avg12_dec", "ridge", "top5"), ("avg12_dec", "mlp", "top5"),
           ("avg12", "ridge", "top5"), ("single", "mse", None)]


def get(e, v, j, k):
    return e[v][j] if k is None else e[v][j][k]


def interp(xs, ys, x):
    o = np.argsort(xs); xs = np.log(np.asarray(xs)[o]); ys = np.asarray(ys)[o]
    lx = np.log(x)
    if lx < xs[0] - 1e-9 or lx > xs[-1] + 1e-9:
        return None
    return float(np.interp(lx, xs, ys))


def main():
    files = sorted(RES.glob("sub-*_s*.json"))
    rows = defaultdict(list)       # (subject, lam) -> list of dicts per seed
    raw = defaultdict(list)
    for f in files:
        r = json.loads(f.read_text())
        if "codecs" not in r:
            continue
        raw[r["subject"]].append(r)
        C = r["codecs"]
        fb = [C[l]["fid"]["bpp"] for l in C]
        for lam, ent in C.items():
            nz = ent["nz"]
            row = {"bpp": nz["bpp"], "fid_bpp": ent["fid"]["bpp"]}
            P = r.get("pca", {})
            pb = [P[q]["bpp"] for q in P]
            for v, j, k in METRICS:
                fy = [get(C[l]["fid"], v, j, k) for l in C]
                row[(v, j, k)] = (get(nz, v, j, k), interp(fb, fy, nz["bpp"]))
                if pb:
                    row[("pca",) + (v, j, k)] = interp(pb, [get(P[q], v, j, k) for q in P], nz["bpp"])
            rows[(r["subject"], lam)].append(row)

    print("## Raw (uncompressed) retrieval, 100-way, mean over seeds\n")
    print("| subject | seeds | voxels | single mlp t5 | single ridge t5 | single lin t5 | avg12 mlp t5 | avg12 ridge t5 | avg12 ridge t1 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for s, rs in sorted(raw.items()):
        m = lambda v, j, k: np.mean([x["raw"][v][j][k] for x in rs])
        print(f"| {s} | {len(rs)} | {rs[0]['n_vox']} | {m('single','mlp','top5'):.3f} | {m('single','ridge','top5'):.3f} | "
              f"{m('single','lin','top5'):.3f} | {m('avg12','mlp','top5'):.3f} | {m('avg12','ridge','top5'):.3f} | {m('avg12','ridge','top1'):.3f} |")

    print("\n## Matched bitrate: NeuroZip vs fidelity interpolated at NZ bpp (mean over seeds)\n")
    print("Cells: NZ / fid@bpp (delta). `-` = NZ bpp outside the fidelity curve's range.\n")
    hdr = ["single mlp t5 (train judge)", "single ridge t5 (indep)", "single lin t5 (indep)",
           "avg12_dec ridge t5 (indep)", "single MSE"]
    keys = [("single", "mlp", "top5"), ("single", "ridge", "top5"), ("single", "lin", "top5"),
            ("avg12_dec", "ridge", "top5"), ("single", "mse", None)]
    print("| subject | lambda_rate | NZ bpp | x vs fp16 | " + " | ".join(hdr) + " |")
    print("|---|---|---|---|" + "---|" * len(hdr))
    agg = defaultdict(list)
    for (s, lam), rs in sorted(rows.items(), key=lambda t: (t[0][0], -float(t[0][1]))):
        bpp = np.mean([x["bpp"] for x in rs])
        reg = "ALL bpp<0.02 (>800x)" if bpp < 0.02 else "ALL bpp>=0.02"
        for k in keys:
            for x in rs:
                if x[k][1] is not None:
                    agg[(reg, k)].append(x[k][0] - x[k][1])
        cells = []
        for k in keys:
            pairs = [x[k] for x in rs if x[k][1] is not None]
            if not pairs:
                cells.append("-"); continue
            a = np.mean([p[0] for p in pairs]); b = np.mean([p[1] for p in pairs])
            agg[(s, k)].append(a - b); agg[("ALL", k)].append(a - b)
            cells.append(f"{a:.3f} / {b:.3f} ({a-b:+.3f})")
        print(f"| {s} | {lam} | {bpp:.4f} | {16/bpp:.0f} | " + " | ".join(cells) + " |")

    print("\n## Context: PCA transform coding interpolated at the NZ bpp (mean over seeds)\n")
    print("| subject | lambda_rate | NZ bpp | single ridge t5 NZ / fid / PCA | avg12_dec ridge t5 NZ / fid / PCA | single MSE NZ / fid / PCA |")
    print("|---|---|---|---|---|---|")
    for (s, lam), rs in sorted(rows.items(), key=lambda t: (t[0][0], -float(t[0][1]))):
        cells = []
        for k in (("single", "ridge", "top5"), ("avg12_dec", "ridge", "top5"), ("single", "mse", None)):
            ok = [x for x in rs if x[k][1] is not None and x.get(("pca",) + k) is not None]
            if not ok:
                cells.append("-"); continue
            cells.append(" / ".join(f"{np.mean(v):.3f}" for v in (
                [x[k][0] for x in ok], [x[k][1] for x in ok], [x[("pca",) + k] for x in ok])))
        print(f"| {s} | {lam} | {np.mean([x['bpp'] for x in rs]):.4f} | " + " | ".join(cells) + " |")

    print("\n## Mean delta (NZ - fid@matched bpp) over matched points\n")
    print("Subject rows: seed-averaged points. `ALL bpp...` rows: every (subject, seed, lambda) point in that rate regime.\n")
    print("| subject | n | " + " | ".join(hdr) + " |")
    print("|---|---|" + "---|" * len(hdr))
    for s in sorted({k[0] for k in agg}):
        n = len(agg[(s, keys[1])])
        cells = []
        for k in keys:
            v = agg[(s, k)]
            cells.append(f"{np.mean(v):+.3f} ({sum(x > 0 for x in v)}/{len(v)} >0)" if v else "-")
        print(f"| {s} | {n} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
