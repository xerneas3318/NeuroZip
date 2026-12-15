"""Grant workstream 3b: multi-judge training.

Why. The repeated-stimulus control (exp_indep_judge.py) showed that about half
of NeuroZip's single-trial gain only exists for the judge it trained through
(A: +7.2 pts) and the rest transfers to independent judges (B conv +4.1,
C ridge +3.3). Question: does training through SEVERAL frozen judges at once
move more of the gain onto judges the codec never saw?

Judges (all trained on the train split only, never on a test image):
  training set T  -- A   attn projector (seed s)        <- the usual NeuroZip judge
                     A2  attn projector (seed s+3000)
                     B2  conv projector (seed s+2000)
  held out H      -- B   conv projector (seed s+1000)   same family as B2, never in training
                     C   ridge EEG->CLIP                 different family, never in training

Codecs per tier, identical init and step count (exp_subjects.py protocol):
  fidelity          base E epochs, then +E epochs, no task term
  neurozip_single   base, then +E epochs, task = cosine through A (as before)
  neurozip_multi    base, then +E epochs, task = mean cosine over T
Total task weight is LAMBDA_TASK in both NeuroZip arms.

Success: neurozip_multi's single-trial gain over fidelity, measured by the
held-out judges B and C, is larger than neurozip_single's.

Run:  python tests/exp_multi_judge.py --subjects sub-01 ... [--seed 0]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from codec import EEGCodec
from exp_subjects import (C_LAT, HIDDEN, BPP_FACTOR, TIERS, LAMBDA_TASK, DEV,
                          seed_all, batches, load_subject, train_judge)
from exp_indep_judge import train_conv_judge, train_ridge, score

OUT = ROOT / "tests" / "results" / "MULTI_JUDGE.json"
VIEWS = ("avg80", "single")
TRAIN_JUDGES = ("A_attn", "A2_attn", "B2_conv")
HELDOUT_JUDGES = ("B_conv_heldout", "C_ridge_heldout")


def train_codec_multi(codec, d, judges, lam_rate, lam_task, epochs, idx, batch=256, lr=2e-3):
    """exp_subjects.train_codec with the task term averaged over several judges."""
    codec.train()
    opt = torch.optim.Adam(codec.parameters(), lr=lr)
    n = idx.numel()
    for _ in range(epochs):
        for b in batches(n, batch, shuffle=True):
            sel = idx[b]
            x = d["x_train"][sel].float()
            xh, bps, _ = codec(x)
            loss = F.mse_loss(xh, x) + lam_rate * bps * BPP_FACTOR
            if lam_task > 0 and judges:
                tgt = F.normalize(d["t_train"][sel], dim=-1)
                task = sum((1 - F.cosine_similarity(j(xh), tgt, dim=-1)).mean() for j in judges)
                loss = loss + lam_task * task / len(judges)
            opt.zero_grad(); loss.backward(); opt.step()
    codec.eval()
    return codec


def subsample(d, cap, seed):
    """Smoke-test helper: keep `cap` random train epochs."""
    n = d["x_train"].shape[0]
    if cap and cap < n:
        keep = torch.randperm(n, generator=torch.Generator().manual_seed(seed))[:cap].to(d["x_train"].device)
        # ridge groups train rows as image-major blocks of 4; keep whole images
        keep = torch.unique(keep // 4) * 4
        keep = (keep[:, None] + torch.arange(4, device=keep.device)).flatten()
        d["x_train"], d["t_train"] = d["x_train"][keep], d["t_train"][keep]


def run_subject(subject, args, log):
    t0 = time.time()
    seed_all(args.seed)
    d = load_subject(subject)
    subsample(d, args.judge_cap, args.seed)
    quiet = lambda s: None
    seed_all(args.seed)
    jA = train_judge(d, args.judge_epochs, log=quiet)
    seed_all(args.seed + 3000)
    jA2 = train_judge(d, args.judge_epochs, log=quiet)
    jB2 = train_conv_judge(d, args.judge_epochs, seed=args.seed + 2000)
    jB = train_conv_judge(d, args.judge_epochs, seed=args.seed + 1000)
    jC, lam = train_ridge(d, log=quiet)
    judges = {"A_attn": jA, "A2_attn": jA2, "B2_conv": jB2,
              "B_conv_heldout": jB, "C_ridge_heldout": jC}
    res = {"seed": args.seed, "ridge_lambda": lam,
           "ceiling_raw": {v: score(judges, *d["views"][v], d) for v in VIEWS}}
    log(f"[{subject}] judges trained ({time.time()-t0:.0f}s); raw single top5 "
        + " ".join(f"{k}={res['ceiling_raw']['single'][k]['top5']:.3f}" for k in judges))

    n = d["x_train"].shape[0]
    idx = torch.randperm(n, generator=torch.Generator().manual_seed(args.seed))[: min(args.train_cap, n)].to(DEV)
    res["codec_train_epochs"] = int(idx.numel())
    train_set = [judges[k] for k in TRAIN_JUDGES]
    res["tiers"] = {}
    for tag, lam_rate in TIERS:
        seed_all(args.seed)
        base = train_codec_multi(EEGCodec(c_lat=C_LAT, hidden=HIDDEN, n_attn=0).to(DEV),
                                 d, [], lam_rate, 0.0, args.codec_epochs, idx)
        state = {k: v.clone() for k, v in base.state_dict().items()}
        arms = {}
        for name, js, lt in (("fidelity", [], 0.0),
                             ("neurozip_single", [jA], LAMBDA_TASK),
                             ("neurozip_multi", train_set, LAMBDA_TASK)):
            c = EEGCodec(c_lat=C_LAT, hidden=HIDDEN, n_attn=0).to(DEV)
            c.load_state_dict(state)
            seed_all(args.seed + 1)
            arms[name] = train_codec_multi(c, d, js, lam_rate, lt, args.codec_epochs, idx)
        r = {}
        for name, c in arms.items():
            r[name] = {v: score(judges, *d["views"][v], d, c) for v in VIEWS}
            r[name]["bpp"] = r[name]["avg80"]["bpp"]
        res["tiers"][tag] = r
        log(f"[{subject}] {tag}: bpp " + " ".join(f"{a}={r[a]['bpp']}" for a in r)
            + " | single top5 held-out " + " ".join(
                f"{k}: " + "/".join(f"{r[a]['single'][k]['top5']:.3f}" for a in r)
                for k in HELDOUT_JUDGES) + " (fid/single/multi)")
    res["secs"] = round(time.time() - t0, 1)
    del d
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--subjects", nargs="+", default=[f"sub-{i:02d}" for i in range(1, 11)])
    a.add_argument("--judge_epochs", type=int, default=12)
    a.add_argument("--codec_epochs", type=int, default=6)
    a.add_argument("--train_cap", type=int, default=32000)
    a.add_argument("--judge_cap", type=int, default=0, help="smoke tests only: subsample train")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", type=str, default=str(OUT))
    a.add_argument("--force", action="store_true")
    args = a.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    allres = json.loads(out.read_text()) if out.exists() else {}
    allres["config"] = {**vars(args), "tiers": TIERS, "lambda_task": LAMBDA_TASK,
                        "train_judges": TRAIN_JUDGES, "heldout_judges": HELDOUT_JUDGES}
    log = lambda s: print(s, flush=True)
    for s in args.subjects:
        if s in allres.get("subjects", {}) and not args.force:
            log(f"[{s}] already done; skipping"); continue
        allres.setdefault("subjects", {})[s] = run_subject(s, args, log)
        out.write_text(json.dumps(allres, indent=1))
        log(f"[{s}] done in {allres['subjects'][s]['secs']}s")


if __name__ == "__main__":
    main()
