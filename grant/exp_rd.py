"""WS1+WS2: full rate-distortion / rate-retrieval sweep, every subject, multi-seed.

Per (subject, seed):
  judges   attn  : attention projector, InfoNCE->CLIP image (the TRAINING judge)
  evaluators (never in any codec loss, different arch AND seed):
           nice  : NICE TSConv encoder (Song et al. 2024)
           lin   : flatten-linear EEGProjectLayer (Wu et al. 2025 family)
           clf   : concept classifier on 75% of raw test reps, scored on the
                   25% unseen reps (single + averaged)
  codecs   for each lambda_rate in the grid:
             base = fidelity E1 epochs  -> branch
             fid  = base + E2 epochs (MSE + rate)
             nz   = base + E2 epochs (MSE + rate + lambda_task * (1-cos) via attn)
           dct   : classical DCT transform codec sweep (keep x step)
  metrics  per codec: bpp (single-trial, the stored unit), MSE, R^2, retrieval
           top1/top5 image+text under every judge on avg80/avg4/single views,
           holdout classifier accuracy; per-channel/per-time error maps on
           avg80 (for the spatial/temporal permutation tests); per-query
           single-trial hits (for bootstrap CIs).

Results: grant/results/rd/<subject>_s<seed>.json (+ .npz with per-query arrays)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nzlab as L

LAMBDAS = [0.5, 0.15, 0.05, 0.015, 0.005, 0.0015, 0.0005]
DCT_GRID = [(16, 1.0), (16, 2.0), (32, 1.0), (32, 2.0), (32, 4.0), (64, 1.0), (64, 2.0), (64, 4.0),
            (125, 2.0), (125, 4.0)]


def run(subject, seed, args):
    out = L.RESULTS / ("rd" + args.tag) / f"{subject}_s{seed}.json"
    if out.exists() and not args.force and "secs" in L.json.loads(out.read_text()):
        L.log(f"[{subject} s{seed}] exists, skip"); return
    t0 = time.time()
    d = L.load_dataset(subject, args.modality)
    C, T = d["C"], d["T"]
    L.log(f"[{subject} s{seed}] loaded C={C} T={T} train={tuple(d['x_train'].shape)} ({time.time()-t0:.0f}s)")
    res = {"subject": subject, "seed": seed, "modality": args.modality,
           "config": {"lambdas": args.lams or LAMBDAS, "E1": args.e1, "E2": args.e2,
                      "lambda_task": args.lam_task, "judge_epochs": args.judge_epochs,
                      "c_lat": args.c_lat, "hidden": args.hidden}}

    judges = {
        "attn": L.train_judge(L.make_attn_judge(C, n_t=T), d, "img", args.judge_epochs, seed=seed, tag="attn"),
        "nice": L.train_judge(L.NICEJudge(C, T), d, "img", args.judge_epochs, lr=3e-4, seed=seed + 100, tag="nice",
                              batch=256 if C <= 64 else 128),
        "lin": L.train_judge(L.LinearJudge(C, T), d, "img", args.judge_epochs, lr=1e-4, wd=1e-2, seed=seed + 200, tag="lin"),
    }
    clf = L.train_classifier(d, steps=args.clf_steps, seed=seed + 300)
    jd = L.CKPT / ("rd" + args.tag) / f"{subject}_s{seed}"
    jd.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.state_dict() for k, v in judges.items()} | {"clf": clf.state_dict()}, jd / "judges.pt")
    L.log(f"[{subject} s{seed}] judges trained ({time.time()-t0:.0f}s)")

    xv = {v: x for v, (x, _) in d["views"].items()}
    hv = d["holdout_views"]
    raw = L.evaluate_recon(xv, d, judges, clf, None, per_query=True,
                           hold_views={k: (x, r) for k, (x, r) in hv.items()})
    res["raw"] = raw
    perq = {"raw_" + jn: raw["single"][jn]["_img_hit5"] for jn in judges}
    L.log(f"[{subject} s{seed}] raw single img top5 " +
          " ".join(f"{jn}={raw['single'][jn]['img_top5']:.3f}" for jn in judges) +
          f" | avg80 attn={raw['avg80']['attn']['img_top5']:.3f} | clf={raw['holdout']}")

    def score(tag, codec_fn):
        xh = {}; bpp = None
        for v, x in xv.items():
            xh[v], b = codec_fn(x)
            if v == "single":
                bpp = float(np.mean(b))
        hold = {k: (codec_fn(x)[0], r) for k, (x, r) in hv.items()}
        xh.update(L.ct_views(xh["single"], d))
        r = L.evaluate_recon(xh, d, judges, clf, xv, per_query=True, hold_views=hold)
        r["bpp"] = bpp
        r["ratio_fp16"] = 16.0 / max(bpp, 1e-9)
        # spatial / temporal error maps on avg80 (for permutation tests)
        err = (xh["avg80"] - xv["avg80"]) ** 2
        r["err_ch_avg80"] = err.mean((0, 2)).tolist()
        r["err_t_avg80"] = err.mean((0, 1)).tolist()
        errs = (xh["single"] - xv["single"]) ** 2
        r["err_ch_single"] = errs.mean((0, 2)).tolist()
        for jn in judges:
            perq[f"{tag}_{jn}"] = r["single"][jn]["_img_hit5"]
        return r

    # ---- classical DCT baseline ----------------------------------------- #
    res["dct"] = {}
    for keep, step in ([] if args.no_dct else DCT_GRID):
        if keep > T:
            continue
        std = L.DCTCodec.fit_std(d["x_train"], T, keep)
        dc = L.DCTCodec(T, keep, step, std)

        def fn(x, dc=dc):
            xs = []
            for i in range(0, x.shape[0], 2000):
                xs.append(dc.roundtrip(x[i:i + 2000].to(L.DEV))[0].cpu())
            return torch.cat(xs), np.zeros(1)
        r = score(f"dct_{keep}_{step}", fn)
        r["bpp"] = dc.rate_bpp(xv["single"])
        r["ratio_fp16"] = 16.0 / max(r["bpp"], 1e-9)
        res["dct"][f"{keep}_{step}"] = r
        L.log(f"[{subject} s{seed}] dct keep={keep} step={step} bpp={r['bpp']:.3f} "
              f"mse1={r['single']['mse']:.3f} attn1={r['single']['attn']['img_top5']:.3f} "
              f"nice1={r['single']['nice']['img_top5']:.3f}")

    # ---- learned codecs -------------------------------------------------- #
    res["codecs"] = {}
    ck = L.CKPT / ("rd" + args.tag) / f"{subject}_s{seed}"
    ck.mkdir(parents=True, exist_ok=True)
    for lam in (args.lams or LAMBDAS):
        base = L.Codec(C, T, args.c_lat, args.hidden)
        L.seed_all(seed)
        base = L.Codec(C, T, args.c_lat, args.hidden)
        base = L.train_codec(base, d, lam, (), args.e1, seed=seed)
        state = {k: v.clone() for k, v in base.state_dict().items()}
        fid = L.train_codec(base, d, lam, (), args.e2, seed=seed + 1, lr=args.lr2)
        nz = L.Codec(C, T, args.c_lat, args.hidden).to(L.DEV)
        nz.load_state_dict(state)
        nz = L.train_codec(nz, d, lam, [(judges["attn"], "img", args.lam_task)], args.e2,
                           seed=seed + 1, lr=args.lr2)
        ent = {}
        for name, m in (("fid", fid), ("nz", nz)):
            ent[name] = score(f"{name}_{lam}", lambda x, m=m: L.reconstruct(m, x))
            torch.save(m.state_dict(), ck / f"{name}_{lam}.pt")
        res["codecs"][str(lam)] = ent
        f, z = ent["fid"], ent["nz"]
        L.log(f"[{subject} s{seed}] lam={lam}: bpp fid={f['bpp']:.3f} nz={z['bpp']:.3f} | "
              f"mse1 {f['single']['mse']:.3f}/{z['single']['mse']:.3f} | single img@5 "
              f"attn {f['single']['attn']['img_top5']:.3f}/{z['single']['attn']['img_top5']:.3f} "
              f"nice {f['single']['nice']['img_top5']:.3f}/{z['single']['nice']['img_top5']:.3f} "
              f"lin {f['single']['lin']['img_top5']:.3f}/{z['single']['lin']['img_top5']:.3f} "
              f"clf {f['holdout']['single_unseen']:.3f}/{z['holdout']['single_unseen']:.3f}")
        L.save_json(res, out)

    res["secs"] = time.time() - t0
    L.save_json(res, out)
    np.savez_compressed(out.with_suffix(".npz"), **perq)
    L.log(f"[{subject} s{seed}] done in {res['secs']:.0f}s")
    del d
    torch.cuda.empty_cache()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--subjects", nargs="+", default=[f"sub-{i:02d}" for i in range(1, 11)])
    a.add_argument("--seeds", nargs="+", type=int, default=[0])
    a.add_argument("--modality", default="eeg")
    a.add_argument("--e1", type=int, default=5)
    a.add_argument("--e2", type=int, default=5)
    a.add_argument("--lr2", type=float, default=1e-3)
    a.add_argument("--lam_task", type=float, default=3.0)
    a.add_argument("--judge_epochs", type=int, default=12)
    a.add_argument("--clf_steps", type=int, default=4000)
    a.add_argument("--c_lat", type=int, default=32)
    a.add_argument("--hidden", type=int, default=128)
    a.add_argument("--force", action="store_true")
    a.add_argument("--tag", default="", help="results subdir suffix, e.g. _wide")
    a.add_argument("--lams", nargs="+", type=float, default=None)
    a.add_argument("--no_dct", action="store_true")
    args = a.parse_args()
    for seed in args.seeds:
        for s in args.subjects:
            run(s, seed, args)


if __name__ == "__main__":
    main()
