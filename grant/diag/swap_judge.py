"""Judge-swap control: train NeuroZip THROUGH the NICE decoder, evaluate with the
attention projector, the linear decoder and the held-out classifier (now independent).
lambda_rate 0.15, shared fidelity warm start, 2 subjects."""
import sys, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import nzlab as L
res = {}
for subj in ["sub-01", "sub-05"]:
    d = L.load_dataset(subj, extra_views=False)
    C, T = d["C"], d["T"]
    J = {"nice": L.train_judge(L.NICEJudge(C, T), d, "img", 12, lr=3e-4, seed=100),
         "attn": L.train_judge(L.make_attn_judge(C), d, "img", 12, seed=0),
         "lin": L.train_judge(L.LinearJudge(C, T), d, "img", 12, lr=1e-4, wd=1e-2, seed=200)}
    clf = L.train_classifier(d, seed=300)
    xv = {v: x for v, (x, _) in d["views"].items()}
    L.seed_all(0)
    base = L.train_codec(L.Codec(), d, 0.15, (), 5, seed=0)
    st = {k: v.clone() for k, v in base.state_dict().items()}
    res[subj] = {}
    for name, cfg in [("fid", ()), ("nz_via_nice", [(J["nice"], "img", 3.0)])]:
        m = L.Codec().to(L.DEV); m.load_state_dict(st)
        m = L.train_codec(m, d, 0.15, cfg, 5, seed=1, lr=1e-3)
        xh = {}; bpp = None
        for v, x in xv.items():
            xh[v], b = L.reconstruct(m, x)
            bpp = float(b.mean()) if v == "single" else bpp
        hold = {k: (L.reconstruct(m, x)[0], r) for k, (x, r) in d["holdout_views"].items()}
        r = L.evaluate_recon(xh, d, J, clf, xv, hold_views=hold); r["bpp"] = bpp
        res[subj][name] = r
        s = r["single"]
        L.log(f"{subj} {name}: bpp={bpp:.3f} nice(train judge)={s['nice']['img_top5']:.3f} attn={s['attn']['img_top5']:.3f} lin={s['lin']['img_top5']:.3f} clf={r['holdout']['single_unseen']:.3f}")
    L.save_json(res, L.RESULTS / "diag_swap_judge.json")
    del d; torch.cuda.empty_cache()
