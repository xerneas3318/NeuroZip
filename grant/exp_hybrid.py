"""Stronger fidelity backbone: classical DCT base layer + learned NeuroZip residual layer.

The conv autoencoder is a weak *fidelity* codec (single-trial MSE ~0.7 where DCT gets ~0.3 at the
same rate). Here a fixed DCT codec (low-pass, quantized, entropy-coded) carries the bulk of the
waveform and a learned codec encodes only the residual x - dct(x). The decoder output is
dct(x) + dec(residual code), and the training loss (MSE + rate + optional task term) is applied to
the full reconstruction, so the residual layer learns to spend its bits on what the base layer
lost that matters (fid: energy; nz: judge-decodable content).

Rate = DCT base rate (empirical entropy, as in exp_rd) + residual-codec modeled rate.
Judges / classifier are the seed-0 exp_rd judges (same evaluators as the main sweep).
Results: grant/results/hybrid/<subject>.json
"""
import os, sys, time, torch
import numpy as np
import torch.nn as nn
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nzlab as L

BASES = [(16, 2.0), (32, 2.0)]      # (keep, step): ~0.07 and ~0.15 bpp alone
LAMS = [0.5, 0.05]
if os.environ.get("NZ_HYB_BASES"):                # e.g. "16:2.0"
    BASES = [(int(a), float(b)) for a, b in (v.split(":") for v in os.environ["NZ_HYB_BASES"].split(","))]
MOD = os.environ.get("NZ_MOD", "eeg")            # eeg | meg
SEED = int(os.environ.get("NZ_HYB_SEED", "0"))   # codec seed (judges stay the seed-0 exp_rd judges)
TAG = ("" if MOD == "eeg" else "_" + MOD)        # judges from ckpt/rd<TAG>
RTAG = TAG + ("" if SEED == 0 else f"_s{SEED}")  # results to results/hybrid<RTAG>
if os.environ.get("NZ_HYB_LAMS"):
    LAMS = [float(v) for v in os.environ["NZ_HYB_LAMS"].split(",")]


class Hybrid(nn.Module):
    def __init__(self, inner, dct, base_bpp):
        super().__init__()
        self.inner, self.dct, self.base_bpp = inner, dct, base_bpp

    def forward(self, x, k=None):
        with torch.no_grad():
            b = self.dct.roundtrip(x)[0]
        rh, bpp = self.inner(x - b, k)
        return b + rh, bpp

    @torch.no_grad()
    def roundtrip(self, x, k=None):
        b = self.dct.roundtrip(x)[0]
        rh, bits = self.inner.roundtrip(x - b, k)
        return b + rh, bits + self.base_bpp


def load_judges(subj, C, T):
    sd = torch.load(L.CKPT / ("rd" + TAG) / f"{subj}_s0" / "judges.pt", map_location=L.DEV)
    J = {"attn": L.make_attn_judge(C, n_t=T), "nice": L.NICEJudge(C, T), "lin": L.LinearJudge(C, T)}
    for k, m in J.items():
        m.load_state_dict(sd[k]); L.freeze(m.to(L.DEV).eval())
    return J, sd


def main(subj):
    out = L.RESULTS / ("hybrid" + RTAG) / f"{subj}.json"
    res = L.json.loads(out.read_text()) if out.exists() else {}
    if "secs" in res and all(f"dct{k}_{st}" in res for k, st in BASES):
        return
    t0 = time.time()
    d = L.load_dataset(subj, MOD)
    C, T = d["C"], d["T"]
    J, sd = load_judges(subj, C, T)
    # classifier: retrain with the same seed as exp_rd (state dict shape depends on internals)
    clf = L.train_classifier(d, seed=300)
    xv = {v: x for v, (x, _) in d["views"].items()}
    hv = d["holdout_views"]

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

    def line(tag, r):
        s = r["single"]
        L.log(f"{subj} {tag:28s} bpp={r['bpp']:.4f} mse={s['mse']:.3f} attn={s['attn']['img_top5']:.3f} "
              f"nice={s['nice']['img_top5']:.3f} lin={s['lin']['img_top5']:.3f} clf={r['holdout']['single_unseen']:.3f}")

    if "raw" not in res:
        res["raw"] = L.evaluate_recon(xv, d, J, clf, None, hold_views=hv)
    for keep, step in BASES:
        bk = f"dct{keep}_{step}"
        std = L.DCTCodec.fit_std(d["x_train"], T, keep)
        dct = L.DCTCodec(T, keep, step, std)
        base_bpp = dct.rate_bpp(xv["single"])
        res.setdefault(bk, {})
        if "base" not in res[bk]:
            def base_fn(x):
                xh = torch.cat([dct.roundtrip(x[i:i + 1000].to(L.DEV).float())[0].cpu()
                                for i in range(0, x.shape[0], 1000)])
                return xh, np.full(x.shape[0], base_bpp)
            r = score(base_fn)
            res[bk]["base"] = r; line(f"{bk} base only", r)
        for lam in LAMS:
            lk = str(lam)
            if lk in res[bk] and len(res[bk][lk]) == 3:
                continue
            L.seed_all(SEED)
            mk = lambda: Hybrid(L.Codec(C, T), dct, base_bpp)
            warm = L.train_codec(mk(), d, lam, (), 5, seed=SEED * 10)
            st = {k: v.clone() for k, v in warm.state_dict().items()}
            res[bk][lk] = {}
            for obj, cfg in [("fid", ()), ("nz", [(J["attn"], "img", 3.0)]), ("nz_feat", [(J["attn"], "feat", 3.0)])]:
                m = mk().to(L.DEV); m.load_state_dict(st)
                m = L.train_codec(m, d, lam, cfg, 5, seed=SEED * 10 + 1, lr=1e-3)
                r = score(lambda x, m=m: L.reconstruct(m, x))
                res[bk][lk][obj] = r; line(f"{bk} lam={lam} {obj}", r)
                L.save_json(res, out)
    res["secs"] = time.time() - t0
    L.save_json(res, out)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        main(s)
        torch.cuda.empty_cache()
