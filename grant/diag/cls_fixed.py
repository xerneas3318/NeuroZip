"""Re-test the category-classifier judge with a working (cosine, scale 20) head.
sub-01, lambda_rate 0.05, same protocol as exp_arch multijudge (shared fidelity warm start)."""
import sys, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import nzlab as L
d = L.load_dataset("sub-01", extra_views=False)
C, T = d["C"], d["T"]
cls = L.train_train_classifier(d, epochs=8, seed=400, cosine_scale=20.0)
idx = torch.randperm(d["x_train"].shape[0])[:4096]
with torch.no_grad():
    acc = (cls(L.getx(d, idx)).argmax(-1) == d["y_train"][idx.to(L.DEV)]).float().mean().item()
L.log(f"category judge train acc {acc:.4f} (chance {1/1654:.4f})")
J = {"attn": L.train_judge(L.make_attn_judge(C), d, "img", 12, seed=0),
     "nice": L.train_judge(L.NICEJudge(C, T), d, "img", 12, lr=3e-4, seed=100),
     "lin": L.train_judge(L.LinearJudge(C, T), d, "img", 12, lr=1e-4, wd=1e-2, seed=200)}
clf = L.train_classifier(d, seed=300)
xv = {v: x for v, (x, _) in d["views"].items()}
L.seed_all(0)
base = L.train_codec(L.Codec(), d, 0.05, (), 5, seed=0)
st = {k: v.clone() for k, v in base.state_dict().items()}
res = {"cls_train_acc": acc}
for name, cfg in [("fid", ()), ("cls", [(cls, "cls", 0.3)]), ("cls_x3", [(cls, "cls", 1.0)]),
                  ("img+cls", [(J["attn"], "img", 3.0), (cls, "cls", 0.3)])]:
    m = L.Codec().to(L.DEV); m.load_state_dict(st)
    m = L.train_codec(m, d, 0.05, cfg, 5, seed=1, lr=1e-3)
    xh = {}; bpp = None
    for v, x in xv.items():
        xh[v], b = L.reconstruct(m, x)
        bpp = float(b.mean()) if v == "single" else bpp
    hold = {k: (L.reconstruct(m, x)[0], r) for k, (x, r) in d["holdout_views"].items()}
    r = L.evaluate_recon(xh, d, J, clf, xv, hold_views=hold); r["bpp"] = bpp
    res[name] = r
    s = r["single"]
    L.log(f"{name}: bpp={bpp:.3f} nice={s['nice']['img_top5']:.3f} lin={s['lin']['img_top5']:.3f} attn={s['attn']['img_top5']:.3f} clf={r['holdout']['single_unseen']:.3f}")
L.save_json(res, L.RESULTS / "diag_cls_fixed.json")
