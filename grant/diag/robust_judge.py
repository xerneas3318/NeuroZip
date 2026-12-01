"""Does a judge ensemble or label-free feature matching stop judge gaming?
sub-05 (where NZ-via-NICE gamed its judge) and sub-01; lambda 0.15.
Variants: via NICE (img), via NICE (feature matching), via attn+NICE (img).
Evaluators: attn, NICE, lin, a SECOND NICE (different seed, never trained through), held-out classifier."""
import sys, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import nzlab as L
res = {}
for subj in ["sub-05", "sub-01"]:
    d = L.load_dataset(subj, extra_views=False)
    C, T = d["C"], d["T"]
    J = {"nice": L.train_judge(L.NICEJudge(C, T), d, "img", 12, lr=3e-4, seed=100),
         "attn": L.train_judge(L.make_attn_judge(C), d, "img", 12, seed=0),
         "lin": L.train_judge(L.LinearJudge(C, T), d, "img", 12, lr=1e-4, wd=1e-2, seed=200),
         "nice2": L.train_judge(L.NICEJudge(C, T), d, "img", 12, lr=3e-4, seed=777)}
    clf = L.train_classifier(d, seed=300)
    xv = {v: x for v, (x, _) in d["views"].items()}
    L.seed_all(0)
    base = L.train_codec(L.Codec(), d, 0.15, (), 5, seed=0)
    st = {k: v.clone() for k, v in base.state_dict().items()}
    res[subj] = {}
    for name, cfg in [("fid", ()), ("via_nice", [(J["nice"], "img", 3.0)]),
                      ("via_nice_feat", [(J["nice"], "feat", 3.0)]),
                      ("via_attn+nice", [(J["attn"], "img", 1.5), (J["nice"], "img", 1.5)])]:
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
        L.log(f"{subj} {name}: bpp={bpp:.3f} nice={s['nice']['img_top5']:.3f} nice2={s['nice2']['img_top5']:.3f} attn={s['attn']['img_top5']:.3f} lin={s['lin']['img_top5']:.3f} clf={r['holdout']['single_unseen']:.3f}")
    L.save_json(res, L.RESULTS / "diag_robust_judge.json")
    del d; torch.cuda.empty_cache()
