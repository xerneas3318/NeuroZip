"""A judge with no CLIP and no images: repetition-contrastive self-supervision.

THINGS-EEG presents every training image 4 times. A judge (same attention-projector architecture as
the CLIP judge) is trained only to map two different repetitions of the same stimulus close together
(InfoNCE over a batch of stimuli). It never sees an image, a caption or a CLIP vector; it needs only
to know which trials repeat a stimulus, which any lab's event log provides.

The codec is then trained with label-free feature matching through this judge, and compared with:
  fid         : MSE + rate only
  feat_clip   : feature matching through the CLIP-trained judge (exp_feat 'feat')
  feat_ssl    : feature matching through the repetition-contrastive judge (no CLIP anywhere)
  feat_rand   : feature matching through an UNTRAINED judge (random-network perceptual control)
All codecs λ_rate 0.5, shared warm start, same steps. Evaluators are the CLIP-aligned exp_rd
judges + held-out classifier (unchanged), so the SSL codec is scored on a target it never trained on.
Judge quality: 200-way test identification between the mean embeddings of two disjoint halves of reps.
Results: grant/results/ssl/<subject>.json
"""
import math, sys, time, torch
import numpy as np
import torch.nn.functional as F
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nzlab as L
from exp_hybrid import load_judges


def train_ssl_judge(d, R, epochs=40, batch=256, lr=5e-4, seed=0):
    L.seed_all(seed)
    C, T = d["C"], d["T"]
    m = L.make_attn_judge(C, n_t=T).to(L.DEV).train()
    N = d["x_train"].shape[0] // R
    steps = epochs * math.ceil(N / batch)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    for _ in range(epochs):
        for b in L.batches(N, batch, True):
            b = b.to(L.DEV)
            r1 = torch.randint(0, R, b.shape, device=L.DEV)
            r2 = (r1 + torch.randint(1, R, b.shape, device=L.DEV)) % R
            za = F.normalize(m(L.getx(d, b * R + r1)), dim=-1)
            zb = m(L.getx(d, b * R + r2))
            loss = L.info_nce(za, zb)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step(); sched.step()
    return L.freeze(m)


@torch.no_grad()
def split_half_id(model, d):
    x = d["views"]["single"][0]
    N, R = d["n_test"], d["r_test"]
    e = F.normalize(L.embed(model, x), dim=-1).reshape(N, R, -1)
    perm = np.random.default_rng(0).permutation(R)
    a = F.normalize(e[:, perm[: R // 2]].mean(1), dim=-1)
    b = F.normalize(e[:, perm[R // 2:]].mean(1), dim=-1)
    rk = (a @ b.t()).argsort(1, descending=True)
    gold = torch.arange(N)[:, None]
    # single-trial: each trial vs the other half's centroids
    st = (F.normalize(e[:, perm[: R // 2]], dim=-1) @ b.t()).argmax(-1) == torch.arange(N)[:, None]
    return {"half_top1": (rk[:, :1] == gold).any(1).float().mean().item(),
            "half_top5": (rk[:, :5] == gold).any(1).float().mean().item(),
            "single_top1": st.float().mean().item()}


def main(subj):
    out = L.RESULTS / "ssl" / f"{subj}.json"
    res = L.json.loads(out.read_text()) if out.exists() else {}
    if "secs" in res:
        return
    t0 = time.time()
    d = L.load_dataset(subj)
    C, T = d["C"], d["T"]
    R = 4
    J, _ = load_judges(subj, C, T)
    clf = L.train_classifier(d, seed=300)
    ssl = train_ssl_judge(d, R)
    L.seed_all(7)
    rand = L.freeze(L.make_attn_judge(C, n_t=T).to(L.DEV))
    res["judge_id"] = {k: split_half_id(m, d) for k, m in (("clip", J["attn"]), ("ssl", ssl), ("rand", rand))}
    L.log(f"{subj} judge split-half identification: {res['judge_id']}")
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
        r["bpp"] = bpp
        return r

    L.seed_all(0)
    warm = L.train_codec(L.Codec(C, T), d, 0.5, (), 5, seed=0)
    st = {k: v.clone() for k, v in warm.state_dict().items()}
    for name, cfg in [("fid", ()), ("feat_clip", [(J["attn"], "feat", 3.0)]),
                      ("feat_ssl", [(ssl, "feat", 3.0)]), ("feat_rand", [(rand, "feat", 3.0)])]:
        if name in res:
            continue
        m = L.Codec(C, T).to(L.DEV); m.load_state_dict(st)
        m = L.train_codec(m, d, 0.5, cfg, 5, seed=1, lr=1e-3)
        r = score(m)
        res[name] = r
        s = r["single"]
        L.log(f"{subj} {name:9s} bpp={r['bpp']:.4f} mse={s['mse']:.3f} attn={s['attn']['img_top5']:.3f} "
              f"nice={s['nice']['img_top5']:.3f} lin={s['lin']['img_top5']:.3f} clf={r['holdout']['single_unseen']:.3f}")
        L.save_json(res, out)
    res["secs"] = time.time() - t0
    L.save_json(res, out)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        main(s)
        torch.cuda.empty_cache()
