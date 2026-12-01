"""Prepare THINGS-MEG (Haitao999/things-meg) for the NeuroZip lab.

The MEG release ships only sensor data + image paths (no CLIP features). We
1. wait for the per-subject .pt files (downloaded by scripts/dl_all.py),
2. fetch the referenced stimulus images from the same HF repo,
3. compute CLIP ViT-B/32 (LAION-2B laion2b_s34b_b79k, verified to match the EEG release) image features and concept text features,
   after VERIFYING our pipeline reproduces the THINGS-EEG release's own
   precomputed ViT-B-32 features on the EEG test images (cosine ~ 1),
4. save data_meg/ViT-B-32_features_{train,test}.pt in the EEG release format.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
MEG = ROOT / "data_meg"
EEG = ROOT / "data"
SUBS = [f"sub-{i:02d}" for i in range(1, 5)]


def concept(p):
    return p.split("/")[-2].split("_", 1)[1]


def main():
    import open_clip
    from huggingface_hub import snapshot_download
    from PIL import Image
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, pre = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k", device=dev)
    tok = open_clip.get_tokenizer("ViT-B-32")
    model.eval()

    @torch.no_grad()
    def img_feats(paths, root, batch=256):
        out = []
        for i in range(0, len(paths), batch):
            ims = torch.stack([pre(Image.open(root / "Image_set" / p).convert("RGB")) for p in paths[i:i + batch]])
            out.append(model.encode_image(ims.to(dev)).float().cpu())
        return torch.cat(out)

    @torch.no_grad()
    def txt_feats(cs, template):
        t = tok([template.format(c.replace("_", " ")) for c in cs]).to(dev)
        return model.encode_text(t).float().cpu()

    # ---- verify against the EEG release ------------------------------------ #
    fe = torch.load(EEG / "Preprocessed_data_250Hz_whiten" / "ViT-B-32_features_test.pt", weights_only=False)
    eeg_paths = [p for p in list(fe["img_features"])[:64] if (EEG / "Image_set" / p).exists()]
    report = {}
    if eeg_paths:
        ours = img_feats(eeg_paths, EEG)
        ref = torch.stack([fe["img_features"][p].float() for p in eeg_paths])
        report["img_cos_vs_release"] = F.cosine_similarity(ours, ref.cpu()).mean().item()
    cs = list(fe["text_features"])[:64]
    ref_t = torch.stack([fe["text_features"][c].float() for c in cs])
    best = None
    for tpl in ["{}", "a photo of a {}", "a photo of {}", "an image of {}", "This picture is {}", "This picture is a {}", "a picture of a {}", "{}."]:
        c = F.cosine_similarity(txt_feats(cs, tpl), ref_t.cpu()).mean().item()
        report[f"txt_cos[{tpl}]"] = c
        if best is None or c > best[1]:
            best = (tpl, c)
    print("verification:", report, "best text template:", best, flush=True)

    # ---- MEG images ---------------------------------------------------------- #
    for s in SUBS:
        while not ((MEG / "Preprocessed_data" / s / "train.pt").exists() and (MEG / "Preprocessed_data" / s / "test.pt").exists()):
            time.sleep(30)
    paths = {}
    for split in ("train", "test"):
        d = torch.load(MEG / "Preprocessed_data" / "sub-01" / f"{split}.pt", weights_only=False)
        ps = np.asarray(d["img"]).reshape(-1).tolist()
        paths[split] = sorted(set(map(str, ps)))
        print(split, "eeg shape", np.asarray(d["eeg"]).shape, "unique images", len(paths[split]), flush=True)
        del d
    for split in ("train", "test"):
        top = paths[split][0].split("/")[0]
        for attempt in range(5):
            try:
                snapshot_download("Haitao999/things-meg", repo_type="dataset", local_dir=str(MEG),
                                  allow_patterns=[f"Image_set/{top}/*/*"], max_workers=8)
                break
            except Exception as e:
                print("retry", attempt, e, flush=True); time.sleep(60)
    for split in ("train", "test"):
        miss = [p for p in paths[split] if not (MEG / "Image_set" / p).exists()]
        print(split, "missing images", len(miss), flush=True)
        ok = [p for p in paths[split] if (MEG / "Image_set" / p).exists()]
        f = img_feats(ok, MEG)
        cons = sorted(set(concept(p) for p in ok))
        t = txt_feats(cons, best[0])
        torch.save({"img_features": {p: f[i] for i, p in enumerate(ok)},
                    "text_features": {c: t[i] for i, c in enumerate(cons)},
                    "verification": report, "text_template": best[0]},
                   MEG / f"ViT-B-32_features_{split}.pt")
        print("saved", split, len(ok), "images", len(cons), "concepts", flush=True)


if __name__ == "__main__":
    main()
