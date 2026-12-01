"""WS3: architecture extensions, each vs its own fidelity control at matched rate.

Parts (select with --parts):
  multijudge  task term from {img, txt, cls, img+txt+cls, feat(label-free)}
              judges: attn->CLIP-image, attn->CLIP-text, attn->1654 train concepts.
              'feat' matches the judge embedding of the ORIGINAL epoch (needs no
              stimulus labels -> usable on unlabeled archives / new labs).
  causal      streaming codec (left-padded convs, per-timestep norms, 28 ms
              algorithmic lookahead) fidelity vs NeuroZip.
  progressive ONE nested-prefix model per objective; decode with the first
              k in {4,8,16,32} latent channels -> 4 rate points from one bitstream.
  rvq         discrete residual-VQ bottleneck (RQ-VAE style, depth 8, K=256),
              quantizer-dropout training -> progressive in depth; fid vs NZ.
  capacity    codec width hidden in {16,32,64,128,256} (edge -> large).
  datascale   codec trained on {4k,16k,66k} epochs.

All evaluated with the training judge (attn img) AND independent evaluators
(NICE, linear, held-out classifier) on avg80 / single views.
Results: grant/results/arch/<subject>_s<seed>.json
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nzlab as L

LAMS = [0.05, 0.005, 0.0005]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--subjects", nargs="+", default=["sub-01", "sub-03", "sub-06"])
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--parts", nargs="+",
                   default=["multijudge", "causal", "progressive", "rvq", "capacity", "datascale"])
    a.add_argument("--e1", type=int, default=5)
    a.add_argument("--e2", type=int, default=5)
    a.add_argument("--lam_task", type=float, default=3.0)
    a.add_argument("--judge_epochs", type=int, default=12)
    args = a.parse_args()
    for s in args.subjects:
        run(s, args)


def run(subject, args):
    seed = args.seed
    out = L.RESULTS / "arch" / f"{subject}_s{seed}.json"
    res = L.json.loads(out.read_text()) if out.exists() else {}
    t0 = time.time()
    d = L.load_dataset(subject, extra_views=False)
    C, T = d["C"], d["T"]
    ck = L.CKPT / "arch" / f"{subject}_s{seed}"
    ck.mkdir(parents=True, exist_ok=True)

    J = {"attn": L.train_judge(L.make_attn_judge(C, n_t=T), d, "img", args.judge_epochs, seed=seed),
         "attn_txt": L.train_judge(L.make_attn_judge(C, n_t=T), d, "txt", args.judge_epochs, seed=seed + 1),
         "nice": L.train_judge(L.NICEJudge(C, T), d, "img", args.judge_epochs, lr=3e-4, seed=seed + 100),
         "lin": L.train_judge(L.LinearJudge(C, T), d, "img", args.judge_epochs, lr=1e-4, wd=1e-2, seed=seed + 200)}
    clf = L.train_classifier(d, seed=seed + 300)
    L.log(f"[{subject}] judges ready ({time.time()-t0:.0f}s)")
    xv = {v: x for v, (x, _) in d["views"].items()}
    hv = d["holdout_views"]
    res["raw"] = L.evaluate_recon(xv, d, J, clf, None, hold_views=hv)

    def score(fn):
        xh, bpp = {}, None
        for v, x in xv.items():
            xh[v], b = fn(x)
            if v == "single":
                bpp = float(np.mean(b))
        hold = {k: (fn(x)[0], r) for k, (x, r) in hv.items()}
        xh.update(L.ct_views(xh["single"], d))
        r = L.evaluate_recon(xh, d, J, clf, xv, hold_views=hold)
        r["bpp"] = bpp
        return r

    def brief(r):
        s = r["single"]
        return (f"bpp={r['bpp']:.3f} mse1={s['mse']:.3f} img5 attn={s['attn']['img_top5']:.3f} "
                f"txt5={s['attn_txt']['txt_top5']:.3f} nice={s['nice']['img_top5']:.3f} "
                f"lin={s['lin']['img_top5']:.3f} clf={r['holdout']['single_unseen']:.3f}")

    def save():
        res["secs"] = time.time() - t0
        L.save_json(res, out)

    def branch_pair(make, lam, variants, tag, idx=None):
        """Shared fidelity warm start -> {variant: codec}. variants: name->judges_cfg."""
        L.seed_all(seed)
        base = L.train_codec(make(), d, lam, (), args.e1, seed=seed, idx=idx)
        state = {k: v.clone() for k, v in base.state_dict().items()}
        outd = {}
        for name, cfg in variants.items():
            m = make().to(L.DEV)
            m.load_state_dict(state)
            m = L.train_codec(m, d, lam, cfg, args.e2, seed=seed + 1, lr=1e-3, idx=idx)
            outd[name] = m
            torch.save(m.state_dict(), ck / f"{tag}_{name}_{lam}.pt")
        return outd

    # ------------------------------------------------------------------ #
    if "multijudge" in args.parts and "multijudge" not in res:
        cls_j = L.train_train_classifier(d, epochs=6, seed=seed + 400)
        lt = args.lam_task
        variants = {
            "fid": (),
            "img": [(J["attn"], "img", lt)],
            "txt": [(J["attn_txt"], "txt", lt)],
            "cls": [(cls_j, "cls", 0.3)],
            "multi": [(J["attn"], "img", lt), (J["attn_txt"], "txt", lt), (cls_j, "cls", 0.3)],
            "feat": [(J["attn"], "feat", lt)],
        }
        r = res.setdefault("multijudge_partial", {})
        for lam in LAMS:
            if str(lam) in r:
                continue
            ms = branch_pair(lambda: L.Codec(C, T), lam, variants, "mj")
            r[str(lam)] = {k: score(lambda x, m=m: L.reconstruct(m, x)) for k, m in ms.items()}
            for k in ms:
                L.log(f"[{subject}] multijudge lam={lam} {k:5s} {brief(r[str(lam)][k])}")
            save()
        res["multijudge"] = res.pop("multijudge_partial"); save()
        del cls_j

    # ------------------------------------------------------------------ #
    if "causal" in args.parts and "causal" not in res:
        r = {}
        for lam in LAMS:
            ms = branch_pair(lambda: L.Codec(C, T, causal=True), lam,
                             {"fid": (), "nz": [(J["attn"], "img", args.lam_task)]}, "causal")
            r[str(lam)] = {k: score(lambda x, m=m: L.reconstruct(m, x)) for k, m in ms.items()}
            for k in ms:
                L.log(f"[{subject}] causal lam={lam} {k} {brief(r[str(lam)][k])}")
        res["causal"] = r; save()

    # ------------------------------------------------------------------ #
    if "progressive" in args.parts and "progressive" not in res:
        r = {}
        pref = [4, 8, 16, 32]
        sampler = lambda: random.choice(pref)
        random.seed(seed)
        for lam in [0.005]:
            L.seed_all(seed)
            make = lambda: L.Codec(C, T, progressive=True)
            base = L.train_codec(make(), d, lam, (), args.e1, seed=seed, prefix_sampler=sampler)
            state = {k: v.clone() for k, v in base.state_dict().items()}
            for name, cfg in (("fid", ()), ("nz", [(J["attn"], "img", args.lam_task)])):
                m = make().to(L.DEV); m.load_state_dict(state)
                m = L.train_codec(m, d, lam, cfg, args.e2, seed=seed + 1, lr=1e-3, prefix_sampler=sampler)
                torch.save(m.state_dict(), ck / f"prog_{name}_{lam}.pt")
                for k in pref:
                    rr = score(lambda x, m=m, k=k: L.reconstruct(m, x, k=k))
                    r.setdefault(name, {})[str(k)] = rr
                    L.log(f"[{subject}] progressive {name} k={k} {brief(rr)}")
        res["progressive"] = r; save()

    # ------------------------------------------------------------------ #
    if "rvq" in args.parts and "rvq" not in res:
        r = {}
        depths = [1, 2, 4, 8]
        random.seed(seed)
        sampler = lambda: random.randint(1, 8)
        L.seed_all(seed)
        make = lambda: L.RVQCodec(C, T, depth=8, K=256)
        base = L.train_codec(make(), d, 0, (), args.e1, seed=seed, rvq=True, prefix_sampler=sampler)
        state = {k: v.clone() for k, v in base.state_dict().items()}
        for name, cfg in (("fid", ()), ("nz", [(J["attn"], "img", args.lam_task)])):
            m = make().to(L.DEV); m.load_state_dict(state)
            m = L.train_codec(m, d, 0, cfg, args.e2, seed=seed + 1, lr=1e-3, rvq=True,
                              prefix_sampler=sampler)
            torch.save(m.state_dict(), ck / f"rvq_{name}.pt")
            for dep in depths:
                rr = score(lambda x, m=m, dep=dep: L.reconstruct(m, x, d_use=dep))
                r.setdefault(name, {})[str(dep)] = rr
                L.log(f"[{subject}] rvq {name} depth={dep} {brief(rr)}")
        res["rvq"] = r; save()

    # ------------------------------------------------------------------ #
    if "capacity" in args.parts and "capacity" not in res:
        r = {}
        for h in [16, 32, 64, 128, 256]:
            ms = branch_pair(lambda h=h: L.Codec(C, T, hidden=h), 0.005,
                             {"fid": (), "nz": [(J["attn"], "img", args.lam_task)]}, f"cap{h}")
            r[str(h)] = {k: score(lambda x, m=m: L.reconstruct(m, x)) for k, m in ms.items()}
            r[str(h)]["params"] = sum(p.numel() for p in ms["fid"].parameters())
            for k in ms:
                L.log(f"[{subject}] capacity h={h} {k} {brief(r[str(h)][k])}")
        res["capacity"] = r; save()

    # ------------------------------------------------------------------ #
    if "datascale" in args.parts and "datascale" not in res:
        r = {}
        n = d["x_train"].shape[0]
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(n, generator=g).to(L.DEV)
        for size in [4000, 16000, n]:
            idx = perm[:size]
            # equalize optimizer steps across sizes (epochs scale inversely)
            e_scale = max(1, round(n / size))
            a1, a2 = args.e1, args.e2
            args.e1, args.e2 = a1 * e_scale, a2 * e_scale
            ms = branch_pair(lambda: L.Codec(C, T), 0.005,
                             {"fid": (), "nz": [(J["attn"], "img", args.lam_task)]}, f"data{size}", idx=idx)
            args.e1, args.e2 = a1, a2
            r[str(size)] = {k: score(lambda x, m=m: L.reconstruct(m, x)) for k, m in ms.items()}
            for k in ms:
                L.log(f"[{subject}] datascale n={size} {k} {brief(r[str(size)][k])}")
        res["datascale"] = r; save()

    save()
    L.log(f"[{subject}] arch done {time.time()-t0:.0f}s")
    del d
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
