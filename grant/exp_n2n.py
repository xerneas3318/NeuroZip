"""Noise2Noise compression: no CLIP, no judge, no images. Only the repetition structure.

A codec sees one single trial and is trained to reconstruct a DIFFERENT repetition of the same
stimulus. Trial noise is independent across repetitions, so the MSE-optimal output is the
stimulus-locked (evoked) component: the codec learns to spend bits on signal that repeats, and
none on noise, without any notion of what the stimulus was.

Variants (λ_rate 0.5, shared fidelity warm start, same steps; sub-01/03/06):
  fid        : MSE(x_hat, x)                          (reference)
  n2n        : MSE(x_hat, x_other_rep)
  n2n_mean   : MSE(x_hat, mean of the other 3 reps)   (lower-variance target)
  feat_clip  : fid + CLIP-judge feature matching       (exp_feat reference)
  n2n_feat   : n2n_mean + CLIP-judge feature matching  (are they complementary?)
  feat_rand  : fid + feature matching through an UNTRAINED judge (random-network control)
Also records the repetition-contrastive SSL judge failure (see FINDINGS).
Results: grant/results/n2n/<subject>.json
"""
import math, sys, time, torch
import numpy as np
import torch.nn.functional as F
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nzlab as L
from exp_hybrid import load_judges

R = 4


def train_n2n(codec, d, lam_rate, target, judges_cfg=(), epochs=5, batch=256, lr=1e-3, seed=1):
    L.seed_all(seed)
    codec = codec.to(L.DEV).train()
    opt = torch.optim.Adam(codec.parameters(), lr=lr)
    n = d["x_train"].shape[0]
    steps = epochs * math.ceil(n / batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    ar = torch.arange(R, device=L.DEV)
    for _ in range(epochs):
        for b in L.batches(n, batch, True):
            sel = b.to(L.DEV)
            x = L.getx(d, sel)
            img, rep = sel // R, sel % R
            if target == "self":
                y = x
            elif target == "other":
                o = (rep + torch.randint(1, R, rep.shape, device=L.DEV)) % R
                y = L.getx(d, img * R + o)
            else:  # mean of the other reps
                xall = L.getx(d, (img[:, None] * R + ar).reshape(-1)).reshape(x.shape[0], R, *x.shape[1:])
                y = (xall.sum(1) - x) / (R - 1)
            xh, bpp = codec(x)
            loss = F.mse_loss(xh, y) + lam_rate * bpp
            if judges_cfg:
                loss = loss + L.task_loss(xh, sel, d, judges_cfg)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(codec.parameters(), 5.0)
            opt.step(); sched.step()
    return codec.eval()


def main(subj):
    out = L.RESULTS / "n2n" / f"{subj}.json"
    res = L.json.loads(out.read_text()) if out.exists() else {}
    if "secs" in res:
        return
    t0 = time.time()
    d = L.load_dataset(subj)
    C, T = d["C"], d["T"]
    J, _ = load_judges(subj, C, T)
    clf = L.train_classifier(d, seed=300)
    L.seed_all(7)
    rand = L.freeze(L.make_attn_judge(C, n_t=T).to(L.DEV))
    xv = {v: x for v, (x, _) in d["views"].items()}
    hv = d["holdout_views"]

    def score(m):
        xh, bpp = {}, None
        for v, x in xv.items():
            xh[v], b = L.reconstruct(m, x)
            if v == "single":
                bpp = float(np.mean(b))
        hold = {k: (L.reconstruct(m, x)[0], r) for k, (x, r) in hv.items()}
        xh.update(L.ct_views(xh["single"], d))
        r = L.evaluate_recon(xh, d, J, clf, xv, hold_views=hold)
        # MSE of the single-trial reconstruction to the 80-rep ERP of its stimulus (evoked fidelity)
        N, Rt = d["n_test"], d["r_test"]
        erp = xv["avg80"].repeat_interleave(Rt, 0)
        r["single"]["mse_to_erp"] = float(((xh["single"] - erp) ** 2).mean())
        r["bpp"] = bpp
        return r

    if "raw" not in res:
        N, Rt = d["n_test"], d["r_test"]
        res["raw_mse_to_erp"] = float(((xv["single"] - xv["avg80"].repeat_interleave(Rt, 0)) ** 2).mean())
    L.seed_all(0)
    warm = L.train_codec(L.Codec(C, T), d, 0.5, (), 5, seed=0)
    st = {k: v.clone() for k, v in warm.state_dict().items()}
    for name, tgt, cfg in [("fid", "self", ()), ("n2n", "other", ()), ("n2n_mean", "mean", ()),
                           ("feat_clip", "self", [(J["attn"], "feat", 3.0)]),
                           ("n2n_feat", "mean", [(J["attn"], "feat", 3.0)]),
                           ("feat_rand", "self", [(rand, "feat", 3.0)])]:
        if name in res:
            continue
        m = L.Codec(C, T).to(L.DEV); m.load_state_dict(st)
        m = train_n2n(m, d, 0.5, tgt, cfg)
        r = score(m)
        res[name] = r
        s = r["single"]
        L.log(f"{subj} {name:9s} bpp={r['bpp']:.4f} mse={s['mse']:.3f} mse_erp={s['mse_to_erp']:.3f} "
              f"attn={s['attn']['img_top5']:.3f} nice={s['nice']['img_top5']:.3f} lin={s['lin']['img_top5']:.3f} "
              f"clf={r['holdout']['single_unseen']:.3f}")
        L.save_json(res, out)
    res["secs"] = time.time() - t0
    L.save_json(res, out)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        main(s)
        torch.cuda.empty_cache()
