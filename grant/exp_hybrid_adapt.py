"""Few-shot adaptation of the pooled (cross-subject) hybrid to a new person.

Per fold: train the extreme-rate hybrid (DCT keep 8 + post-filter + RQ 256x2, NZ-feat) on the other 9 subjects
(cached pool, NZ_XS_PER epochs each, as exp_hybrid_xsub), then fine-tune it on n random train epochs of the
held-out subject, n in {1000, 4000} (of ~66k), for a fixed 600 steps:
  adapt_fid : MSE only (needs no labels or judge: unlabelled recordings from the new person)
  adapt_pooljudge: MSE + feature matching through the ensemble of the 9 training subjects' judges, applied to the
              new person's unlabelled epochs: fully label-free adaptation.
  adapt_feat: MSE + feature matching through the held-out subject's own judge. NOTE: that judge is the
              seed-0 exp_rd judge, trained on the subject's FULL labelled train split, so this arm is an upper
              bound for "a lab that has a calibrated judge", not a strict few-shot judge.
Also re-scores the un-adapted pooled codec (n = 0). DCT std / base stay those of the pool.
Results: grant/results/hybrid_adapt/<heldout>.json
"""
import math, sys, time, torch
import numpy as np
import torch.nn.functional as F
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nzlab as L
from exp_hybrid import load_judges
from exp_hybrid2 import CondRQHybrid
import exp_hybrid_xsub as X

import os
NS = [int(v) for v in os.environ.get("NZ_AD_NS", "1000,4000").split(",")]
STEPS = int(os.environ.get("NZ_AD_STEPS", "600"))
OUTDIR = "hybrid_adapt" + ("" if STEPS == 600 else f"_steps{STEPS}") + os.environ.get("NZ_AD_TAG", "")
ARMS = os.environ.get("NZ_AD_ARMS", "adapt_fid,adapt_feat").split(",")


def finetune(m, d, idx, judge, seed, lr=3e-4, batch=128):
    L.seed_all(seed)
    m = m.to(L.DEV).train()
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    for step in range(STEPS):
        sel = idx[torch.randint(0, idx.numel(), (batch,), generator=g)].to(L.DEV)
        x = L.getx(d, sel)
        xh, commit = m(x)
        loss = F.mse_loss(xh, x) + 0.25 * commit
        if judge is not None:
            js = judge if isinstance(judge, (list, tuple)) else [judge]
            tl = 0.0
            for j in js:
                with torch.no_grad():
                    tgt = j(x)
                tl = tl + (1 - F.cosine_similarity(j(xh), tgt, dim=-1)).mean()
            loss = loss + 3.0 * tl / len(js)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
        opt.step()
    return m.eval()


def main(held):
    out = L.RESULTS / OUTDIR / f"{held}.json"
    if out.exists() and "secs" in L.json.loads(out.read_text()):
        return
    t0 = time.time()
    P, judges = X.pool()
    idx = (P["sid"] != X.SUBS.index(held)).nonzero().squeeze(1)
    g = torch.Generator().manual_seed(0)
    samp = idx[torch.randperm(idx.numel(), generator=g)[:20000].to(idx.device)].sort().values.cpu()
    std = L.DCTCodec.fit_std(P["x_train"][samp], X.T, X.KEEP)
    dct = L.DCTCodec(X.T, X.KEEP, 2.0, std)

    d = L.load_dataset(held)
    J, _ = load_judges(held, X.C, X.T)
    clf = L.train_classifier(d, seed=300)
    xv = {v: x for v, (x, _) in d["views"].items()}
    hv = d["holdout_views"]
    base_bpp = dct.rate_bpp(xv["single"])

    def score(m):
        xh, bpp = {}, None
        for v, x in xv.items():
            xh[v], b = L.reconstruct(m, x)
            if v == "single":
                bpp = float(np.mean(b))
        hold = {k: (L.reconstruct(m, x)[0], r) for k, (x, r) in hv.items()}
        xh.update(L.ct_views(xh["single"], d))
        r = L.evaluate_recon(xh, d, J, clf, xv, hold_views=hold)
        r["bpp"] = bpp
        return r

    def line(tag, r):
        s = r["single"]
        L.log(f"adapt {held} {tag:16s} bpp={r['bpp']:.4f} mse={s['mse']:.3f} nice={s['nice']['img_top5']:.3f} "
              f"lin={s['lin']['img_top5']:.3f} clf={r['holdout']['single_unseen']:.3f}")

    mk = lambda: CondRQHybrid(L.RVQCodec(X.C, X.T, depth=2, K=256), dct, base_bpp, X.C)
    L.seed_all(0)
    warm = X.train(mk(), P, judges, 5, 0, 2e-3, False, idx)
    st = {k: v.clone() for k, v in warm.state_dict().items()}
    pooled = mk().to(L.DEV); pooled.load_state_dict(st)
    pooled = X.train(pooled, P, judges, 5, 1, 1e-3, True, idx)
    pst = {k: v.clone() for k, v in pooled.state_dict().items()}
    res = {"heldout": held, "per_subject": X.PER, "steps": STEPS, "judge_note": "adapt_feat uses the full-data exp_rd judge"}
    res["pooled"] = score(pooled); line("pooled (n=0)", res["pooled"])
    L.save_json(res, out)
    n_all = d["x_train"].shape[0]
    for n in NS:
        gi = torch.Generator().manual_seed(1000 + n)
        sub = torch.randperm(n_all, generator=gi)[:n]
        arms = [("adapt_fid", None), ("adapt_feat", J["attn"])]
        if "adapt_fewjudge" in ARMS:
            # strict few-shot: a judge trained ONLY on the same n labelled epochs used for adaptation
            dsub = {"x_train": d["x_train"][sub], "t_img": d["t_img"][sub.to(L.DEV)]}
            ep = int(min(150, max(12, round(12 * 66000 / n))))
            fj = L.train_judge(L.make_attn_judge(X.C, n_t=X.T), dsub, "img", ep, seed=500 + n)
            res[f"fewjudge_{n}_epochs"] = ep
            res[f"fewjudge_{n}_raw_single"] = L.retrieval(L.embed(fj, xv["single"]), d["views"]["single"][1], d)
            L.log(f"adapt {held} few-shot judge n={n}: raw single img@5 {res[f'fewjudge_{n}_raw_single']['img_top5']:.3f}")
            arms.append(("adapt_fewjudge", fj))
        # label-free: feature matching through the 9 OTHER subjects' judges (no labels from the new person)
        arms.append(("adapt_pooljudge", [j for k, j in enumerate(judges) if X.SUBS[k] != held]))
        for arm, judge in arms:
            if arm not in ARMS:
                continue
            m = mk().to(L.DEV); m.load_state_dict(pst)
            m = finetune(m, d, sub, judge, seed=n)
            r = score(m)
            res[f"{arm}_{n}"] = r; line(f"{arm} n={n}", r)
            L.save_json(res, out)
    res["secs"] = time.time() - t0
    L.save_json(res, out)
    del d
    torch.cuda.empty_cache()


if __name__ == "__main__":
    for s in sys.argv[1:]:
        main(s)
