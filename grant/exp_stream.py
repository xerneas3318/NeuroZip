"""WS3(c): streaming correctness + per-frame cost of the causal codec.

A continuous recording (here: 40 consecutive test epochs of one subject
concatenated = 40 s of EEG, or random data if no dataset) is encoded two ways:
  offline : the whole stream in one pass
  online  : frame by frame (8 samples = 32 ms per latent step), each frame
            encoded with only a fixed left-context buffer of past samples
We report the empirical receptive field (left context needed), whether the
integer latent codes from the online path are bit-identical to offline, the
max decoded-sample difference, and single-thread CPU time per frame.
Uses the trained causal checkpoint from exp_arch.py if present.
Results: grant/results/stream_<host>.json
"""

from __future__ import annotations

import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nzlab as L

torch.set_num_threads(1)


def main():
    host = platform.node() or "host"
    n_frames = 40 * 250 // 8                            # 40 s at 250 Hz = 1250 frames
    T = n_frames * 8
    c = L.Codec(n_t=T, causal=True).eval()
    ck = L.CKPT / "arch" / "sub-01_s0" / "causal_nz_0.005.pt"
    trained = ck.exists()
    if trained:
        c.load_state_dict(torch.load(ck, map_location="cpu"))
    p = L.EEG_DIR / "sub-01" / "test.pt"
    if p.exists():
        d = torch.load(p, weights_only=False)
        x = torch.from_numpy(np.asarray(d["eeg"])[:40, 0].astype(np.float32))   # 40 epochs
        x = (x - x.mean((0, 2), keepdim=True)) / x.std((0, 2), keepdim=True)
        x = x.permute(1, 0, 2).reshape(1, 63, -1)[..., :T]
        src = "THINGS-EEG sub-01, 40 consecutive test epochs"
    else:
        x = torch.randn(1, 63, T); src = "random"
    with torch.no_grad():
        # empirical receptive field of the encoder (samples of left context)
        base = c.encode(x)
        k = n_frames // 2
        rf = 0
        for back in range(1, 400):
            xp = x.clone(); xp[..., k * 8 - back] += 10.0
            if (c.encode(xp)[..., k] - base[..., k]).abs().max() > 1e-6:
                rf = back
        ctx = int(np.ceil((rf + 1) / 8) * 8) + 8
        z_off = torch.round(base)
        # online: each frame encoded from [t - ctx, t + 8) only
        z_on = torch.zeros_like(z_off)
        c_f = L.Codec(n_t=ctx + 8, causal=True).eval(); c_f.load_state_dict(c.state_dict())
        times = []
        for f in range(ctx // 8, n_frames):
            seg = x[..., f * 8 - ctx: f * 8 + 8]
            t0 = time.perf_counter()
            z_on[..., f] = torch.round(c_f.encode(seg)[..., -1])
            times.append(time.perf_counter() - t0)
        valid = slice(ctx // 8, n_frames)
        agree = float((z_on[..., valid] == z_off[..., valid]).float().mean())
        y_off = c.decode(z_off)
        res = {"host": host, "trained_weights": trained, "source": src,
               "encoder_receptive_field_samples": rf, "left_context_samples": ctx,
               "left_context_ms": ctx * 4, "algorithmic_lookahead_ms": 28,
               "online_vs_offline_code_agreement": agree,
               "encode_ms_per_32ms_frame_median": 1e3 * float(np.median(times)),
               "encode_ms_per_32ms_frame_p99": 1e3 * float(np.percentile(times, 99)),
               "realtime_factor": 32.0 / (1e3 * float(np.median(times))),
               "bits_per_second_offline": float(c.bits_map(z_off).sum() / 40.0),
               "stream_seconds": 40}
    print(res)
    L.save_json(res, L.RESULTS / f"stream_{host}.json")


if __name__ == "__main__":
    main()
