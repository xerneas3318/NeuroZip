"""VQ-VAE (one codebook) vs RQ-VAE (residual codebooks) vs scalar, with and without the task loss.

Same encoder/decoder as every other codec; only the bottleneck differs. Dedicated models per
config (no quantizer dropout), shared fidelity warm start per config, then fid vs NeuroZip
(CLIP-image through the attention judge) vs NeuroZip-feat (label-free feature matching).
Rate: fixed-length bits = depth*32*log2(K)/15750 per sample, and the empirical-entropy rate of the
code indices on the test single trials (what an adaptive entropy coder would achieve).
Results: grant/results/vq/<subject>.json
"""
import math, os, sys, time, torch
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nzlab as L

CONFIGS = [("VQ K16", 1, 16), ("VQ K256", 1, 256), ("VQ K4096", 1, 4096),
           ("RQ 16x2", 2, 16), ("RQ 16x3", 3, 16), ("RQ 64x2", 2, 64),
           ("RQ 256x2", 2, 256), ("RQ 256x4", 4, 256)]
if os.environ.get("NZ_VQ_CONFIGS"):   # e.g. "VQ K256,RQ 16x2" for the 10-subject replication
    _keep = os.environ["NZ_VQ_CONFIGS"].split(",")
    CONFIGS = [c for c in CONFIGS if c[0] in _keep]


def entropy_bpp(m, x, n_samples):
    idx = torch.cat([m.indices(x[i:i + 1000].to(L.DEV)).cpu() for i in range(0, x.shape[0], 1000)])
    Q, D, Tl = idx.shape
    bits, used = 0.0, []
    for d in range(D):
        v = idx[:, d].reshape(-1).numpy()
        _, c = np.unique(v, return_counts=True)
        p = c / c.sum()
        bits += -(p * np.log2(p)).sum() * Tl          # per epoch, stationary over time
        used.append(len(c) / m.K)
    return bits / n_samples, used


for subj in sys.argv[1:]:
    out = L.RESULTS / "vq" / f"{subj}.json"
    prev = L.json.loads(out.read_text()) if out.exists() else {}
    if "secs" in prev or (prev and all(c[0] in prev and len(prev[c[0]]) == 3 for c in CONFIGS)):
        continue
    t0 = time.time()
    d = L.load_dataset(subj, extra_views=False)
    C, T = d["C"], d["T"]
    J = {"attn": L.train_judge(L.make_attn_judge(C), d, "img", 12, seed=0),
         "nice": L.train_judge(L.NICEJudge(C, T), d, "img", 12, lr=3e-4, seed=100),
         "lin": L.train_judge(L.LinearJudge(C, T), d, "img", 12, lr=1e-4, wd=1e-2, seed=200)}
    clf = L.train_classifier(d, seed=300)
    xv = {v: x for v, (x, _) in d["views"].items()}
    res = prev or {"raw": L.evaluate_recon(xv, d, J, clf, None, hold_views=d["holdout_views"])}
    for name, depth, K in CONFIGS:
        if name in res and len(res[name]) == 3:
            continue
        L.seed_all(0)
        make = lambda: L.RVQCodec(C, T, depth=depth, K=K)
        base = L.train_codec(make(), d, 0, (), 5, seed=0, rvq=True)
        st = {k: v.clone() for k, v in base.state_dict().items()}
        res[name] = {}
        for obj, cfg in [("fid", ()), ("nz", [(J["attn"], "img", 3.0)]), ("nz_feat", [(J["attn"], "feat", 3.0)])]:
            m = make().to(L.DEV); m.load_state_dict(st)
            m = L.train_codec(m, d, 0, cfg, 5, seed=1, lr=1e-3, rvq=True)
            xh = {}
            for v, x in xv.items():
                xh[v], _ = L.reconstruct(m, x)
            hold = {k: (L.reconstruct(m, x)[0], r) for k, (x, r) in d["holdout_views"].items()}
            xh.update(L.ct_views(xh["single"], d))
            r = L.evaluate_recon(xh, d, J, clf, xv, hold_views=hold)
            r["bpp_fixed"] = m.bpp()
            r["bpp_entropy"], r["codebook_usage"] = entropy_bpp(m, xv["single"], C * T)
            res[name][obj] = r
            s = r["single"]
            L.log(f"{subj} {name:9s} {obj:7s} bpp fixed={r['bpp_fixed']:.4f} ent={r['bpp_entropy']:.4f} "
                  f"use={np.mean(r['codebook_usage']):.2f} mse={s['mse']:.3f} nice={s['nice']['img_top5']:.3f} "
                  f"lin={s['lin']['img_top5']:.3f} clf={r['holdout']['single_unseen']:.3f}")
        L.save_json(res, out)
    res["secs"] = time.time() - t0
    L.save_json(res, out)
    del d; torch.cuda.empty_cache()
