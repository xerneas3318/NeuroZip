"""Hybrid v2: variants of the DCT-base + learned-residual codec (base = DCT keep 16, step 2).

  scalar   : the exp_hybrid residual codec (reference, λ_rate 0.5)
  cond     : decoder-side post-filter that sees the decoded base AND the residual decode
             (x_hat = b + r_hat + P([b, r_hat]), P zero-initialised); no extra bits
  rq       : fixed-length residual: RQ-VAE 256x4 on the residual (0.065 bpp + base)
  rq2      : RQ-VAE 256x2 on the residual (0.033 bpp + base)
  h16      : tiny residual codec (hidden 16, ~35k params) for the edge
  cond_rq  : RQ 256x4 residual + the conditioned post-filter (fully fixed-length enhancement layer)
Each: fid / nz (CLIP-image judge) / nz_feat, shared fidelity warm start, same steps as exp_hybrid.
Results: grant/results/hybrid2/<subject>.json
"""
import os, sys, time, torch
import numpy as np
import torch.nn as nn
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nzlab as L
from exp_hybrid import Hybrid, load_judges, MOD, TAG   # NZ_MOD=meg -> MEG data + rd_meg judges
STEP = float(os.environ.get("NZ_H2_STEP", "2.0"))      # DCT base quantizer step
KEEP = int(os.environ.get("NZ_H2_KEEP", "16"))         # DCT base coefficients kept per channel
SEED = int(os.environ.get("NZ_H2_SEED", "0"))          # codec seed

VARIANTS = os.environ.get("NZ_H2", "scalar,cond,rq,rq2,h16").split(",")
OBJS = os.environ.get("NZ_H2_OBJS", "fid,nz,nz_feat").split(",")


class CondHybrid(Hybrid):
    def __init__(self, inner, dct, base_bpp, C, h=64):
        super().__init__(inner, dct, base_bpp)
        self.post = nn.Sequential(nn.Conv1d(2 * C, h, 7, padding=3), nn.GELU(), nn.Conv1d(h, C, 1))
        nn.init.zeros_(self.post[2].weight); nn.init.zeros_(self.post[2].bias)

    def _out(self, b, rh):
        return b + rh + self.post(torch.cat([b, rh], 1))

    def forward(self, x, k=None):
        with torch.no_grad():
            b = self.dct.roundtrip(x)[0]
        rh, bpp = self.inner(x - b, k)
        return self._out(b, rh), bpp

    @torch.no_grad()
    def roundtrip(self, x, k=None):
        b = self.dct.roundtrip(x)[0]
        rh, bits = self.inner.roundtrip(x - b, k)
        return self._out(b, rh), bits + self.base_bpp


class RQHybrid(Hybrid):
    """inner is an RVQCodec; forward returns (x_hat, commit) for train_codec(rvq=True)."""
    def forward(self, x, d_use=None):
        with torch.no_grad():
            b = self.dct.roundtrip(x)[0]
        rh, commit = self.inner(x - b, d_use)
        return b + rh, commit

    @torch.no_grad()
    def roundtrip(self, x, d_use=None):
        b = self.dct.roundtrip(x)[0]
        rh, bpp = self.inner.roundtrip(x - b, d_use)
        return b + rh, bpp + self.base_bpp


class CondRQHybrid(RQHybrid):
    """RQ residual + the base-conditioned decoder-side post-filter."""
    def __init__(self, inner, dct, base_bpp, C, h=64):
        super().__init__(inner, dct, base_bpp)
        self.post = nn.Sequential(nn.Conv1d(2 * C, h, 7, padding=3), nn.GELU(), nn.Conv1d(h, C, 1))
        nn.init.zeros_(self.post[2].weight); nn.init.zeros_(self.post[2].bias)

    def forward(self, x, d_use=None):
        with torch.no_grad():
            b = self.dct.roundtrip(x)[0]
        rh, commit = self.inner(x - b, d_use)
        return b + rh + self.post(torch.cat([b, rh], 1)), commit

    @torch.no_grad()
    def roundtrip(self, x, d_use=None):
        b = self.dct.roundtrip(x)[0]
        rh, bpp = self.inner.roundtrip(x - b, d_use)
        return b + rh + self.post(torch.cat([b, rh], 1)), bpp + self.base_bpp


def main(subj):
    out = L.RESULTS / ("hybrid2" + TAG + ("" if STEP == 2.0 else f"_step{STEP}") + ("" if KEEP == 16 else f"_keep{KEEP}")
                       + ("" if SEED == 0 else f"_s{SEED}")) / f"{subj}.json"
    res = L.json.loads(out.read_text()) if out.exists() else {}
    if "secs" in res and all(v in res and all(o in res[v] for o in OBJS) for v in VARIANTS):
        return
    t0 = time.time()
    d = L.load_dataset(subj, MOD)
    C, T = d["C"], d["T"]
    J, _ = load_judges(subj, C, T)
    clf = L.train_classifier(d, seed=300)
    xv = {v: x for v, (x, _) in d["views"].items()}
    hv = d["holdout_views"]
    std = L.DCTCodec.fit_std(d["x_train"], T, KEEP)
    dct = L.DCTCodec(T, KEEP, STEP, std)
    base_bpp = dct.rate_bpp(xv["single"])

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

    makers = {
        "scalar": (lambda: Hybrid(L.Codec(C, T), dct, base_bpp), False),
        "cond": (lambda: CondHybrid(L.Codec(C, T), dct, base_bpp, C), False),
        "rq": (lambda: RQHybrid(L.RVQCodec(C, T, depth=4, K=256), dct, base_bpp), True),
        "rq2": (lambda: RQHybrid(L.RVQCodec(C, T, depth=2, K=256), dct, base_bpp), True),
        "h16": (lambda: Hybrid(L.Codec(C, T, hidden=16), dct, base_bpp), False),
        "cond_rq": (lambda: CondRQHybrid(L.RVQCodec(C, T, depth=4, K=256), dct, base_bpp, C), True),
        "cond_rq1": (lambda: CondRQHybrid(L.RVQCodec(C, T, depth=1, K=256), dct, base_bpp, C), True),
        "cond_rq2": (lambda: CondRQHybrid(L.RVQCodec(C, T, depth=2, K=256), dct, base_bpp, C), True),
        "cond_rq3": (lambda: CondRQHybrid(L.RVQCodec(C, T, depth=3, K=256), dct, base_bpp, C), True),
    }
    for var in VARIANTS:
        if var in res and all(o in res[var] for o in OBJS):
            continue
        mk, rvq = makers[var]
        L.seed_all(SEED)
        warm = L.train_codec(mk(), d, 0.5, (), 5, seed=SEED * 10, rvq=rvq)
        st = {k: v.clone() for k, v in warm.state_dict().items()}
        res.setdefault(var, {})
        for obj, cfg in [("fid", ()), ("nz", [(J["attn"], "img", 3.0)]), ("nz_feat", [(J["attn"], "feat", 3.0)])]:
            if obj not in OBJS or obj in res[var]:
                continue
            m = mk().to(L.DEV); m.load_state_dict(st)
            m = L.train_codec(m, d, 0.5, cfg, 5, seed=SEED * 10 + 1, lr=1e-3, rvq=rvq)
            r = score(lambda x, m=m: L.reconstruct(m, x))
            r["params_residual"] = sum(p.numel() for p in m.parameters())
            res[var][obj] = r
            s = r["single"]
            L.log(f"{subj} {var:6s} {obj:7s} bpp={r['bpp']:.4f} mse={s['mse']:.3f} nice={s['nice']['img_top5']:.3f} "
                  f"lin={s['lin']['img_top5']:.3f} clf={r['holdout']['single_unseen']:.3f} params={r['params_residual']:,}")
            L.save_json(res, out)
    res["secs"] = time.time() - t0
    L.save_json(res, out)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        main(s)
        torch.cuda.empty_cache()
