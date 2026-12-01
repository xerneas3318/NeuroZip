"""WS3 deployment range: edge/CPU characterization of the codec family.

For each width (hidden in {16,32,64,128,256}) and the causal variant:
  params, MACs per 1-s epoch (encoder / decoder), model bytes (fp32/fp16/int8),
  single-thread CPU latency for encode and decode (PyTorch eager and
  ONNX Runtime), real-time factor (seconds of EEG encoded per CPU-second),
  and int8 dynamic quantization (ONNX Runtime) fidelity measured as the
  fraction of integer latent codes identical to fp32 (bitstream agreement)
  on real EEG epochs.
Uses trained capacity-sweep checkpoints from exp_arch.py when present.
Results: grant/results/edge_<host>.json
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nzlab as L

torch.set_num_threads(1)


def macs(model, x):
    tot = [0]

    def hook(m, i, o):
        if isinstance(m, nn.Conv1d):
            tot[0] += o.numel() * (m.in_channels // m.groups) * m.kernel_size[0]
        elif isinstance(m, nn.ConvTranspose1d):
            tot[0] += i[0].numel() * m.out_channels * m.kernel_size[0]
    hs = [m.register_forward_hook(hook) for m in model.modules()]
    with torch.no_grad():
        model(x)
    for h in hs:
        h.remove()
    return tot[0]


class Enc(nn.Module):
    def __init__(self, c):
        super().__init__(); self.c = c

    def forward(self, x):
        return self.c.encode(x)


class Dec(nn.Module):
    def __init__(self, c):
        super().__init__(); self.c = c

    def forward(self, z):
        return self.c.decode(z)


def bench(fn, x, n=30):
    for _ in range(3):
        fn(x)
    t = time.perf_counter()
    for _ in range(n):
        fn(x)
    return (time.perf_counter() - t) / n


def main():
    host = platform.node() or "host"
    out = L.RESULTS / f"edge_{host}.json"
    x1 = torch.randn(1, 63, 250)
    real = None
    p = L.EEG_DIR / "sub-01" / "test.pt"
    if p.exists():
        d = torch.load(p, weights_only=False)
        xr = torch.from_numpy(np.asarray(d["eeg"])[:, :4].reshape(-1, 63, 250).astype(np.float32))
        real = (xr - xr.mean((0, 2), keepdim=True)) / xr.std((0, 2), keepdim=True)
    res = {"host": host, "cpu": platform.processor() or platform.machine(), "threads": 1, "models": {}}
    try:
        import onnxruntime as ort
        from onnxruntime.quantization import quantize_dynamic, QuantType
    except Exception:
        ort = None
    tmp = L.ROOT / "grant" / "ckpt" / "onnx"
    tmp.mkdir(parents=True, exist_ok=True)
    configs = [(f"h{h}", dict(hidden=h)) for h in (16, 32, 64, 128, 256)] + [("h128_causal", dict(hidden=128, causal=True))]
    for name, cfg in configs:
        c = L.Codec(**cfg).eval()
        ck = L.CKPT / "arch" / "sub-01_s0" / (f"cap{cfg['hidden']}_nz_0.005.pt" if not cfg.get("causal") else "causal_nz_0.005.pt")
        trained = ck.exists()
        if trained:
            c.load_state_dict(torch.load(ck, map_location="cpu"))
        enc, dec = Enc(c).eval(), Dec(c).eval()
        z = torch.round(enc(x1)).detach()
        n_par = sum(p.numel() for p in c.parameters())
        n_enc = sum(p.numel() for p in c.stem_conv.parameters()) + sum(p.numel() for p in c.enc.parameters()) \
            + sum(p.numel() for p in c.to_latent.parameters()) + sum(p.numel() for p in c.stem_norm.parameters())
        r = {"trained_weights": trained, "params": n_par, "params_encoder": n_enc,
             "bytes_fp32": n_par * 4, "bytes_fp16": n_par * 2, "bytes_int8": n_par,
             "macs_encoder": macs(enc, x1), "macs_decoder": macs(dec, z)}
        with torch.no_grad():
            r["torch_encode_ms"] = 1e3 * bench(enc, x1)
            r["torch_decode_ms"] = 1e3 * bench(dec, z)
        r["rtf_encode_torch"] = 1.0 / (r["torch_encode_ms"] / 1e3)
        if ort is not None:
            fe = tmp / f"{name}_enc.onnx"
            torch.onnx.export(enc, x1, fe, input_names=["x"], output_names=["y"], opset_version=17,
                              dynamic_axes={"x": {0: "b"}, "y": {0: "b"}}, dynamo=False)
            fq = tmp / f"{name}_enc_int8.onnx"
            quantize_dynamic(str(fe), str(fq), weight_type=QuantType.QInt8)
            so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
            s32 = ort.InferenceSession(str(fe), so, providers=["CPUExecutionProvider"])
            s8 = ort.InferenceSession(str(fq), so, providers=["CPUExecutionProvider"])
            xn = x1.numpy()
            r["ort_fp32_encode_ms"] = 1e3 * bench(lambda a: s32.run(None, {"x": a}), xn)
            r["ort_int8_encode_ms"] = 1e3 * bench(lambda a: s8.run(None, {"x": a}), xn)
            r["onnx_int8_bytes"] = os.path.getsize(fq)
            r["onnx_fp32_bytes"] = os.path.getsize(fe)
            if real is not None:
                xs = real[:2000].numpy()
                y32 = np.round(np.concatenate([s32.run(None, {"x": xs[i:i + 250]})[0] for i in range(0, len(xs), 250)]))
                y8 = np.round(np.concatenate([s8.run(None, {"x": xs[i:i + 250]})[0] for i in range(0, len(xs), 250)]))
                r["int8_code_agreement"] = float((y32 == y8).mean())
                r["int8_code_nonzero_agreement"] = float((y32 == y8)[y32 != 0].mean()) if (y32 != 0).any() else None
        res["models"][name] = r
        print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    L.save_json(res, out)


if __name__ == "__main__":
    main()
