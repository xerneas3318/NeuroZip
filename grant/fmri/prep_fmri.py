"""Prepare THINGS-fMRI single-trial betas (figshare 20492835, betas_csv) for exp_fmri.

Per subject:
  voxels  : union of all provided visual ROIs in VoxelMetadata (early visual /
            pRF-defined V1..TO2, V3a/b, and category-selective EBA/FFA/OFA/STS/
            PPA/RSC/TOS/LOC + IT), i.e. all voxels with any ROI flag set.
  trials  : 8,640 train trials (720 concepts x 12 images, each shown once) and
            1,200 test trials (100 images x 12 reps). Catch trials already removed.
  targets : CLIP ViT-B/32 TEXT features of "a photo of a <concept>" from open_clip
            laion2b_s34b_b79k (the checkpoint behind the THINGS-EEG feature file).
            CLIP image features were not used: the THINGS-EEG feature file covers
            74% of fMRI train images and 0% of the fMRI test images.
Writes data_fmri_full/prep/<subject>.npz
usage: python -I grant/fmri/prep_fmri.py <repo_root> sub-01 [sub-02 ...]
"""
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

ROIS = ["V1", "V2", "V3", "hV4", "VO1", "VO2", "LO1 (prf)", "LO2 (prf)", "TO1", "TO2", "V3b", "V3a",
        "lEBA", "rEBA", "lFFA", "rFFA", "lOFA", "rOFA", "lSTS", "rSTS", "lPPA", "rPPA", "lRSC", "rRSC",
        "lTOS", "rTOS", "lLOC", "rLOC", "IT"]


def main():
    root = Path(sys.argv[1]); subs = sys.argv[2:]
    D = root / "data_fmri_full" / "betas_csv"; out = root / "data_fmri_full" / "prep"
    clip = torch.load(out / "clip_text_vitb32.pt", weights_only=False)
    cidx = {c: i for i, c in enumerate(clip["concepts"])}
    T = clip["text_features"].numpy().astype(np.float32)
    for s in subs:
        cols = pd.read_csv(D / f"{s}_VoxelMetadata.csv", nrows=0).columns
        rois = [r for r in ROIS if r in cols]
        vm = pd.read_csv(D / f"{s}_VoxelMetadata.csv", usecols=["voxel_id", "nc_testset"] + rois)
        sel = np.where((vm[rois].values > 0).any(1))[0]
        sm = pd.read_csv(D / f"{s}_StimulusMetadata.csv")
        assert (sm.trial_id.values == np.arange(len(sm))).all()
        with h5py.File(D / f"{s}_ResponseData.h5", "r") as f:
            g = f["ResponseData"]
            vid = g["block1_values"][:, 0]
            assert (vid == vm.voxel_id.values).all(), "voxel order mismatch"
            B = g["block0_values"]
            assert B.shape[1] == len(sm)
            X = np.concatenate([B[sel[i:i + 2000]] for i in range(0, len(sel), 2000)], 0).T  # (trials, D)
        X = X.astype(np.float32)
        bad = ~np.isfinite(X).all(0)
        X, sel = X[:, ~bad], sel[~bad]
        tr = (sm.trial_type == "train").values; te = (sm.trial_type == "test").values
        xtr = X[tr]; ctr = sm.concept.values[tr]
        smte = sm[te].reset_index(drop=True)
        stims = sorted(smte.stimulus.unique())
        xte = np.stack([X[te][(smte.stimulus == st).values] for st in stims])     # (100, 12, D)
        cte = [smte.concept[smte.stimulus == st].iloc[0] for st in stims]
        info = (f"union of {len(rois)} ROIs ({','.join(rois)}); {len(sel)} voxels "
                f"(dropped {int(bad.sum())} non-finite); median nc_testset {np.median(vm.nc_testset.values[sel]):.1f}")
        np.savez(out / f"{s}.npz", xtr=xtr, xte=xte.astype(np.float32),
                 ttr=T[[cidx[c] for c in ctr]], tr_key=np.array(ctr), gallery=T[[cidx[c] for c in cte]],
                 te_stim=np.array(stims), te_concept=np.array(cte), voxel_id=vm.voxel_id.values[sel],
                 target_kind="clip_text:" + clip["model"] + " prompt=" + clip["prompt"], roi_info=info)
        print(s, xtr.shape, xte.shape, info, "absmax", float(np.abs(X).max()), flush=True)


if __name__ == "__main__":
    main()
