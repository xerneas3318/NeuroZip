"""Real file sizes for the shipped v4 codecs (sub-01), decoder included.

Until now most NeuroZip rates were the prior's modeled bits. This script
writes the actual bitstream with the range coder (tests/exp_priors.py), decodes
it, checks the integer latents come back identical, and reports:

  * modeled vs range-coded bits per EEG sample, on all 200 avg80 test epochs
    and on all 16,000 single trials, as one stream per view;
  * per-file overhead when every trial is its own stream (sample of 500);
  * the size of what a reader must also hold: decoder + prior (fp32 and fp16),
    and the judge needed for search;
  * total bits per sample with the decoder amortized over archives of
    10k / 100k / 1M / 10M trials (the tufazip-style "count the decoder" number).

Runs on CPU; no training. Results -> tests/results/REAL_BITS.{json,md}.

Run:  python tests/exp_real_bits.py [--ckpt ~/.neurozip/checkpoints]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import data as td
from codec import EEGCodec
from exp_priors import range_code_latents

TIERS = ("low", "med", "high", "xhigh")
N_CH, N_T = 63, 250
SAMPLES = N_CH * N_T
CORPUS = (10_000, 100_000, 1_000_000, 10_000_000)
OUT = ROOT / "tests" / "results"


def load_codec(path):
    st = torch.load(path, weights_only=False, map_location="cpu")
    cfg = st.get("config", {})
    m = EEGCodec(c_lat=cfg.get("c_lat", 32), hidden=cfg.get("hidden", 128), n_attn=cfg.get("n_attn", 0))
    m.load_state_dict(st["model"]); m.eval()
    return m


@torch.no_grad()
def latents(codec, x, batch=500):
    out, modeled = [], 0.0
    for i in range(0, x.shape[0], batch):
        y = torch.round(codec.encoder(x[i:i + batch]))
        modeled += codec.prior.bits(y).item() * y[0].numel() * y.shape[0]
        out.append(y.to(torch.int64))
    return torch.cat(out).numpy(), modeled


def nparams(mod):
    return sum(p.numel() for p in mod.parameters())


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--ckpt", default=str(Path.home() / ".neurozip" / "checkpoints"))
    a.add_argument("--per_file_sample", type=int, default=500)
    args = a.parse_args()
    ck = Path(args.ckpt)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    te = td.ThingsEEG(split="test", subject="sub-01")
    avg80, _, _ = te.trial_averaged()
    single, _ = te.single_trial()
    views = {"avg80": avg80.float(), "single": single.float()}
    rng = np.random.default_rng(0)
    pf_idx = np.sort(rng.choice(single.shape[0], args.per_file_sample, replace=False))

    judge_params = None
    jp = ck / "clip_proj.pt"
    if jp.exists():
        st = torch.load(jp, weights_only=False, map_location="cpu")
        judge_params = sum(v.numel() for v in st["model"].values())

    res = {"subject": "sub-01", "checkpoints": str(ck), "judge_params": judge_params,
           "judge_bytes_fp16": None if judge_params is None else 2 * judge_params, "codecs": {}}
    for t in TIERS:
        for kind in ("fidelity", "neurozip"):
            p = ck / f"{kind}_v4_{t}.pt"
            if not p.exists():
                continue
            t0 = time.time()
            m = load_codec(p)
            log_b = m.prior.log_b.detach().numpy()
            dec_params = nparams(m.decoder) + nparams(m.prior)
            r = {"decoder_params": dec_params, "decoder_bytes_fp32": 4 * dec_params,
                 "decoder_bytes_fp16": 2 * dec_params, "encoder_params": nparams(m.encoder)}
            for v, x in views.items():
                lat, modeled_bits = latents(m, x)
                rc = range_code_latents(lat, log_b)
                n = x.shape[0]
                r[v] = {"n_epochs": n,
                        "bpp_modeled": round(modeled_bits / (n * SAMPLES), 5),
                        "bpp_range_coded": round(rc["actual_bits"] / (n * SAMPLES), 5),
                        "coder_overhead_pct": round(100 * (rc["actual_bits"] / rc["theoretical_bits"] - 1), 4),
                        "roundtrip_ok": rc["roundtrip_ok"],
                        "ratio_vs_fp16": round(16 / (rc["actual_bits"] / (n * SAMPLES)), 1)}
            # one stream per trial: adds the coder's flush bytes to every file
            lat, _ = latents(m, views["single"][torch.from_numpy(pf_idx)])
            per = [range_code_latents(lat[i:i + 1], log_b) for i in range(lat.shape[0])]
            r["single_per_file"] = {
                "n_files": len(per),
                "bpp_range_coded": round(sum(q["actual_bits"] for q in per) / (len(per) * SAMPLES), 5),
                "mean_bytes_per_file": round(sum(q["actual_bits"] for q in per) / 8 / len(per), 1),
                "roundtrip_ok": all(q["roundtrip_ok"] for q in per)}
            # decoder amortized over a corpus of single trials (one stream)
            data_bpp = r["single"]["bpp_range_coded"]
            r["total_bpp_with_decoder_fp32"] = {
                str(N): round(data_bpp + 8 * r["decoder_bytes_fp32"] / (N * SAMPLES), 5) for N in CORPUS}
            r["secs"] = round(time.time() - t0, 1)
            res["codecs"][f"{kind}_v4_{t}"] = r
            print(f"{kind}_v4_{t}: single modeled={r['single']['bpp_modeled']} coded={data_bpp} "
                  f"({r['single']['ratio_vs_fp16']}x) rt={r['single']['roundtrip_ok']} | per-file "
                  f"{r['single_per_file']['mean_bytes_per_file']} B | decoder {r['decoder_bytes_fp32']/1e6:.2f} MB "
                  f"| {r['secs']}s", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "REAL_BITS.json").write_text(json.dumps(res, indent=1))
    write_md(res)


def write_md(res):
    L = ["# Real file sizes (shipped v4 codecs, sub-01)", "",
         "Generated by `tests/exp_real_bits.py`. Bits per EEG sample (bpp); uncompressed fp16 = 16 bpp. "
         "\"Coded\" = an actual range-coded bitstream, decoded and checked identical to the encoder's integer latents.", "",
         "## Data only", "",
         "| codec | view | modeled bpp | coded bpp | ratio vs fp16 | coder overhead | round trip |",
         "|---|---|---|---|---|---|---|"]
    for name, r in res["codecs"].items():
        for v in ("avg80", "single"):
            q = r[v]
            L.append(f"| {name} | {v} ({q['n_epochs']:,}) | {q['bpp_modeled']:.4f} | {q['bpp_range_coded']:.4f} | "
                     f"{q['ratio_vs_fp16']}x | {q['coder_overhead_pct']:+.3f}% | {'ok' if q['roundtrip_ok'] else 'FAIL'} |")
    L += ["", "## One file per trial", "",
          "Coding every trial as its own stream adds the coder's flush bytes to each file.", "",
          "| codec | one-stream bpp | per-file bpp | mean bytes per trial file | round trip |", "|---|---|---|---|---|"]
    for name, r in res["codecs"].items():
        L.append(f"| {name} | {r['single']['bpp_range_coded']:.4f} | {r['single_per_file']['bpp_range_coded']:.4f} | "
                 f"{r['single_per_file']['mean_bytes_per_file']} | {'ok' if r['single_per_file']['roundtrip_ok'] else 'FAIL'} |")
    L += ["", "## Counting the decoder", "",
          "Total bpp = coded single-trial data + decoder and prior weights (fp32) spread over an archive of N single trials.",
          f"Search additionally needs the judge: {res['judge_params']:,} parameters "
          f"({res['judge_bytes_fp16']/1e6:.2f} MB at fp16)." if res["judge_params"] else "", "",
          "| codec | decoder (fp32) | " + " | ".join(f"N = {N:,}" for N in CORPUS) + " |",
          "|---|---|" + "---|" * len(CORPUS)]
    for name, r in res["codecs"].items():
        L.append(f"| {name} | {r['decoder_bytes_fp32']/1e6:.2f} MB | "
                 + " | ".join(f"{r['total_bpp_with_decoder_fp32'][str(N)]:.4f}" for N in CORPUS) + " |")
    (OUT / "REAL_BITS.md").write_text("\n".join(L) + "\n")
    print("->", OUT / "REAL_BITS.md")


if __name__ == "__main__":
    main()
