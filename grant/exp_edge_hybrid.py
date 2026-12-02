"""CPU cost of the hybrid codec (DCT base + residual layer), one thread, PyTorch eager.

Encoder = DCT analysis + quantize + inverse DCT (to form the residual) + residual encoder (+ RQ index
search for the fixed-length variants). Decoder = inverse DCT + residual decoder (+ post-filter).
Latency is weight-independent, so untrained weights are used. 1 s of 63-ch EEG per epoch.
Results: grant/results/edge_hybrid_<host>.json
"""
import json, platform, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nzlab as L
from exp_hybrid2 import Hybrid, CondHybrid, RQHybrid, CondRQHybrid

torch.set_num_threads(1)
L.DEV = "cpu"
C, T = 63, 250


def timeit(fn, x, n=200):
    for _ in range(10):
        fn(x)
    t = time.perf_counter()
    for _ in range(n):
        fn(x)
    return (time.perf_counter() - t) / n * 1e3


def main():
    dct = L.DCTCodec(T, 16, 2.0, torch.ones(C, 16))
    dct.M = dct.M.cpu(); dct.coef_std = dct.coef_std.cpu()
    models = {
        "hybrid h128 scalar": Hybrid(L.Codec(C, T), dct, 0.0),
        "hybrid h128 cond+RQ256x4": CondRQHybrid(L.RVQCodec(C, T, depth=4, K=256), dct, 0.0, C),
        "hybrid h16 scalar": Hybrid(L.Codec(C, T, hidden=16), dct, 0.0),
        "hybrid h16 RQ256x4": RQHybrid(L.RVQCodec(C, T, hidden=16, depth=4, K=256), dct, 0.0),
    }
    x = torch.randn(1, C, T)
    out = {"host": platform.node(), "cpu": platform.processor() or platform.machine(), "models": {}}
    with torch.no_grad():
        out["dct_only_ms"] = timeit(lambda v: dct.roundtrip(v), x)
        for name, m in models.items():
            m.eval()
            inner = m.inner
            rq = isinstance(inner, L.RVQCodec)
            core = inner.base if rq else inner

            def enc(v):
                b = dct.roundtrip(v)[0]
                if rq:
                    return inner.indices(v - b)
                return torch.round(core.encode(v - b))

            def dec(v, codes=enc(x)):
                b = dct.roundtrip(v)[0]          # stands in for decoding the DCT symbols
                if rq:
                    zq = sum(inner.codebooks[d][codes[:, d]] for d in range(codes.shape[1])).transpose(1, 2)
                    rh = core.decode(zq)
                else:
                    rh = core.decode(codes)
                if hasattr(m, "post"):
                    rh = rh + m.post(torch.cat([b, rh], 1))
                return b + rh

            p = sum(q.numel() for q in m.parameters())
            enc_p = sum(q.numel() for n_, q in core.named_parameters() if not n_.startswith(("from_latent", "dec", "head")))
            r = {"params_total": p, "params_encoder": enc_p, "encode_ms": timeit(enc, x), "decode_ms": timeit(dec, x)}
            r["realtime_factor_encode"] = 1000.0 / r["encode_ms"]
            out["models"][name] = r
            print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    print("DCT only (analysis+synthesis) ms:", round(out["dct_only_ms"], 3))
    (L.RESULTS / f"edge_hybrid_{platform.node().split('.')[0]}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
