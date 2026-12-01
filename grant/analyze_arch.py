"""Summaries for exp_arch (WS3), exp_pooled (WS1 cross-subject), exp_edge, MEG.

Writes grant/results/ARCH_SUMMARY.md (+ figures/arch_*.png).
Every number is a mean over the subjects present (n shown), single-trial view
unless stated. Evaluators: attn (training judge), nice / lin (independent
contrastive judges, different architecture), clf (held-out classifier top-1 on
unseen reps), txt (text-CLIP top-5 via the text judge).
"""

from __future__ import annotations

import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"


def m(r, ev):
    s = r["single"]
    return {"attn": s["attn"]["img_top5"], "nice": s["nice"]["img_top5"], "lin": s["lin"]["img_top5"],
            "txt": s.get("attn_txt", {}).get("txt_top5", float("nan")),
            "clf": r["holdout"]["single_unseen"], "mse": s.get("mse", 0.0), "bpp": r["bpp"]}[ev]


EVS = ["bpp", "mse", "attn", "nice", "lin", "txt", "clf"]


def row(label, rs):
    vals = []
    for ev in EVS:
        x = [m(r, ev) for r in rs]
        mu = np.nanmean(x)
        vals.append(f"{mu:.3f}" if ev in ("bpp", "mse") else f"{100*mu:.1f}")
    return f"| {label} | " + " | ".join(vals) + f" | {len(rs)} |"


HDR = ("| variant | bpp | MSE | img@5 attn | img@5 NICE | img@5 lin | txt@5 | clf@1 | n |\n"
       "|---|---|---|---|---|---|---|---|---|")


def arch(md):
    runs = [json.load(open(f)) for f in sorted(glob.glob(str(RES / "arch" / "*.json")))]
    if not runs:
        return
    md += ["# WS3: architecture extensions (single-trial view)", "",
           "Each extension vs its own fidelity control, shared warm start, same steps. "
           "Raw (uncompressed) reference:", "", HDR, row("raw (no compression)", [dict(r["raw"], bpp=16.0) for r in runs]), ""]
    for part, title, note in [
        ("multijudge", "Multi-judge task terms", "img = CLIP-image judge (default NeuroZip); txt = CLIP-text judge; "
         "cls = 1,654-way train-concept classifier; multi = img+txt+cls; feat = label-free feature matching "
         "(judge embedding of the original epoch as target, needs no stimulus labels)."),
        ("causal", "Streaming / causal codec (28 ms algorithmic lookahead)", "")]:
        rs = [r for r in runs if part in r]
        if not rs:
            continue
        md += [f"## {title}", "", note, ""] if note else [f"## {title}", ""]
        for lam in rs[0][part]:
            md += [f"**lambda_rate = {lam}**", "", HDR]
            for v in rs[0][part][lam]:
                md.append(row(v, [r[part][lam][v] for r in rs if lam in r[part]]))
            md.append("")
    rs = [r for r in runs if "progressive" in r]
    if rs:
        md += ["## Progressive: one nested-prefix bitstream, decoded at 4 prefix lengths", "",
               "Rows: objective / latent channels decoded (k of 32).", "", HDR]
        for obj in ("fid", "nz"):
            for k in rs[0]["progressive"][obj]:
                md.append(row(f"{obj} k={k}", [r["progressive"][obj][k] for r in rs]))
        md.append("")
    rs = [r for r in runs if "rvq" in r]
    if rs:
        md += ["## Discrete bottleneck: residual VQ (RQ-VAE style), depth-progressive", "",
               "8 codebooks x 256 entries, quantizer-dropout training; fixed-length rate "
               "(bpp = depth x 32 x 8 bits / 15,750 samples).", "", HDR]
        for obj in ("fid", "nz"):
            for k in rs[0]["rvq"][obj]:
                md.append(row(f"{obj} depth={k}", [r["rvq"][obj][k] for r in rs]))
        md.append("")
    rs = [r for r in runs if "capacity" in r]
    if rs:
        md += ["## Capacity scaling (codec width, lambda_rate = 0.005)", "",
               "| hidden | params | " + HDR.split("\n")[0][2:], "|---|---|" + HDR.split("\n")[1][1:]]
        for h in rs[0]["capacity"]:
            for obj in ("fid", "nz"):
                rr = [r["capacity"][h][obj] for r in rs if h in r["capacity"]]
                md.append(f"| {h} | {rs[0]['capacity'][h]['params']:,} " + row(obj, rr)[0:])
        md.append("")
    rs = [r for r in runs if "datascale" in r]
    if rs:
        md += ["## Training-set size (equal optimizer steps, lambda_rate = 0.005)", "", HDR]
        for n in rs[0]["datascale"]:
            for obj in ("fid", "nz"):
                md.append(row(f"{obj} n={n}", [r["datascale"][n][obj] for r in rs if n in r["datascale"]]))
        md.append("")


def pooled(md):
    fs = sorted(glob.glob(str(RES / "pooled" / "*.json")))
    if not fs:
        return
    runs = [json.load(open(f)) for f in fs]
    md += ["# WS1: cross-subject (leave-one-subject-out) with a subject-adapter judge", "",
           "pool0 = pooled judge with the mean subject layer (zero-shot); poolcal = subject layer "
           "fitted on the held-out subject's labeled train split (body frozen); own = within-subject "
           "judge. Codecs: pool_* trained on the other 9 subjects only; own_* trained on the "
           "held-out subject (ceiling).", "",
           "| held-out | raw img@5 pool0 | poolcal | own | NICE |", "|---|---|---|---|---|"]
    for r in runs:
        s = r["raw"]["single"]
        md.append(f"| {r['heldout']} | {100*s['pool0']['img_top5']:.1f} | {100*s['poolcal']['img_top5']:.1f} | "
                  f"{100*s['own']['img_top5']:.1f} | {100*s['nice']['img_top5']:.1f} |")
    md += ["", "| lambda | codec | bpp | MSE | img@5 own judge | img@5 NICE | img@5 poolcal | clf@1 | n |",
           "|---|---|---|---|---|---|---|---|---|"]
    lams = runs[0]["codecs"].keys()
    for lam in lams:
        for k in ("pool_fid", "pool_nz", "own_fid", "own_nz"):
            rr = [r["codecs"][lam][k] for r in runs if lam in r.get("codecs", {})]
            if not rr:
                continue
            g = lambda f: np.mean([f(x) for x in rr])
            md.append(f"| {lam} | {k} | {g(lambda x: x['bpp']):.3f} | {g(lambda x: x['single']['mse']):.3f} | "
                      f"{100*g(lambda x: x['single']['own']['img_top5']):.1f} | {100*g(lambda x: x['single']['nice']['img_top5']):.1f} | "
                      f"{100*g(lambda x: x['single']['poolcal']['img_top5']):.1f} | {100*g(lambda x: x['holdout']['single_unseen']):.1f} | {len(rr)} |")
    md.append("")


def edge(md):
    fs = sorted(glob.glob(str(RES / "edge_*.json")))
    for f in fs:
        e = json.load(open(f))
        md += [f"# Edge / CPU characterization ({e['host']}, {e['cpu']}, 1 thread)", "",
               "| model | params | enc MMACs/epoch | int8 size (KB) | encode ms/epoch (torch) | ORT fp32 | ORT int8 | real-time factor | int8 code agreement |",
               "|---|---|---|---|---|---|---|---|---|"]
        for n, r in e["models"].items():
            md.append(f"| {n}{'' if r['trained_weights'] else ' (untrained)'} | {r['params']:,} | {r['macs_encoder']/1e6:.1f} | "
                      f"{r.get('onnx_int8_bytes', r['bytes_int8'])/1024:.0f} | {r['torch_encode_ms']:.2f} | "
                      f"{r.get('ort_fp32_encode_ms', float('nan')):.2f} | {r.get('ort_int8_encode_ms', float('nan')):.2f} | "
                      f"{r['rtf_encode_torch']:.0f}x | {r.get('int8_code_agreement', float('nan')):.3f} |")
        md.append("")


def stream(md):
    for f in sorted(glob.glob(str(RES / "stream_*.json"))):
        e = json.load(open(f))
        md += [f"# Streaming causal codec ({e['host']}, 1 thread, trained={e['trained_weights']})", "",
               f"- {e['stream_seconds']} s continuous stream ({e['source']}), encoded frame by frame (8 samples = 32 ms)",
               f"- encoder receptive field {e['encoder_receptive_field_samples']} samples; left-context buffer "
               f"{e['left_context_samples']} samples ({e['left_context_ms']} ms); algorithmic lookahead {e['algorithmic_lookahead_ms']} ms",
               f"- online vs offline integer-code agreement: {e['online_vs_offline_code_agreement']:.5f}",
               f"- encode time per 32 ms frame: median {e['encode_ms_per_32ms_frame_median']:.3f} ms, p99 "
               f"{e['encode_ms_per_32ms_frame_p99']:.3f} ms (real-time factor {e['realtime_factor']:.0f}x)",
               f"- modeled rate on this stream: {e['bits_per_second_offline']:.0f} bits/s "
               f"(raw fp16: {63*250*16} bits/s)", ""]


def main():
    md = []
    arch(md); pooled(md); edge(md); stream(md)
    (RES / "ARCH_SUMMARY.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
