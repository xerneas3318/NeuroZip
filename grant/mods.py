"""Non-EEG modalities for the task-aware codec: loaders that turn each public dataset into
fixed-size multichannel windows + a downstream task, cached as data_other/cache/<name>.npz.

Every loader returns dict(x_train, y_train, x_test, y_test, task, n_classes, C, T, fs, meta):
  x_*  : float16 (N, C, T), z-scored per channel with TRAIN statistics
  y_*  : int64 (N,) for task="multiclass", float32 (N, K) for task="multilabel"
Splits are by subject / patient / recording wherever the dataset allows (never random windows),
so the test set is new people or new sessions.

  ptbxl    ECG, 12 leads x 1000 samples (10 s @ 100 Hz), 5 diagnostic superclasses (multilabel),
           PTB-XL recommended folds: 1-9 train, 10 test (patient-disjoint).
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data_other"
CACHE = DATA / "cache"


def _zscore(xtr, xte):
    """Per-channel z-score with train stats, accumulated in chunks (no full float64 copy)."""
    C = xtr.shape[1]
    s1 = np.zeros(C); s2 = np.zeros(C); n = 0
    for i in range(0, len(xtr), 4096):
        b = xtr[i:i + 4096].astype(np.float64)
        s1 += b.sum((0, 2)); s2 += (b ** 2).sum((0, 2)); n += b.shape[0] * b.shape[2]
    m = (s1 / n)[None, :, None]; s = (np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 0)) + 1e-6)[None, :, None]
    out = []
    for x in (xtr, xte):
        y = np.empty(x.shape, np.float16)
        for i in range(0, len(x), 4096):
            y[i:i + 4096] = ((x[i:i + 4096] - m) / s).astype(np.float16)
        out.append(y)
    return out[0], out[1]


def _cached(name, build):
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{name}.npz"
    if not p.exists():
        d = build()
        np.savez(p, **{k: v for k, v in d.items() if isinstance(v, np.ndarray)},
                 _meta=np.array(repr({k: v for k, v in d.items() if not isinstance(v, np.ndarray)})))
    z = np.load(p, allow_pickle=False)
    d = {k: z[k] for k in z.files if k != "_meta"}
    d.update(ast.literal_eval(str(z["_meta"])))
    return d


# --------------------------------------------------------------------------- #
def _build_ptbxl():
    import pandas as pd
    import wfdb
    base = next((DATA / "ptbxl").glob("ptb-xl-*"))
    db = pd.read_csv(base / "ptbxl_database.csv", index_col="ecg_id")
    db.scp_codes = db.scp_codes.apply(ast.literal_eval)
    st = pd.read_csv(base / "scp_statements.csv", index_col=0)
    st = st[st.diagnostic == 1]
    classes = ["NORM", "MI", "STTC", "CD", "HYP"]
    def sup(codes):
        return sorted({st.loc[c].diagnostic_class for c in codes if c in st.index})
    db["sup"] = db.scp_codes.apply(sup)
    db = db[db.sup.map(len) > 0]
    X = np.stack([wfdb.rdsamp(str(base / f))[0].T for f in db.filename_lr]).astype(np.float32)  # (N, 12, 1000)
    Y = np.array([[c in s for c in classes] for s in db.sup], dtype=np.float32)
    te = (db.strat_fold == 10).values
    xtr, xte = _zscore(X[~te], X[te])
    return dict(x_train=xtr, y_train=Y[~te], x_test=xte, y_test=Y[te], task="multilabel",
                n_classes=5, C=12, T=1000, fs=100, classes=classes,
                meta="PTB-XL 1.0.3, records100, superclasses, folds 1-9 train / 10 test")


def _build_sleepedf():
    """Sleep-EDF Expanded, sleep-cassette: EEG Fpz-Cz, EEG Pz-Oz, EOG horizontal @ 100 Hz, 30 s epochs.
    Stages W / N1 / N2 / N3 (S3+S4) / REM; wake trimmed to 30 min around the sleep period (standard).
    Subject-disjoint split: subject number % 5 == 0 -> test."""
    import glob, mne
    mne.set_log_level("ERROR")
    base = DATA / "sleepedf" / "sleep-cassette"
    hyp = {Path(h).name[:6]: h for h in glob.glob(str(base / "*-Hypnogram.edf"))}
    stage = {"Sleep stage W": 0, "Sleep stage 1": 1, "Sleep stage 2": 2, "Sleep stage 3": 3,
             "Sleep stage 4": 3, "Sleep stage R": 4}
    xs = {True: [], False: []}; ys = {True: [], False: []}; nrec = {True: 0, False: 0}
    for f in sorted(glob.glob(str(base / "*-PSG.edf"))):
        key = Path(f).name[:6]
        if key not in hyp:
            continue
        r = mne.io.read_raw_edf(f, preload=True, include=["EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal"])
        sig = r.get_data().astype(np.float32) * 1e6                      # uV, (3, n)
        lab = np.full(sig.shape[1] // 3000, -1)
        for a in mne.read_annotations(hyp[key]):
            if a["description"] in stage:
                i0 = int(round(a["onset"] / 30)); i1 = i0 + int(round(a["duration"] / 30))
                lab[i0:min(i1, len(lab))] = stage[a["description"]]
        sl = np.flatnonzero(lab > 0)
        if len(sl) == 0:
            continue
        lo, hi = max(0, sl[0] - 60), min(len(lab), sl[-1] + 61)
        idx = np.arange(lo, hi); idx = idx[lab[idx] >= 0]
        ep = sig[:, : len(lab) * 3000].reshape(3, len(lab), 3000).transpose(1, 0, 2)[idx]
        test = int(key[3:5]) % 5 == 0
        xs[test].append(ep); ys[test].append(lab[idx]); nrec[test] += 1
    xtr, xte = np.concatenate(xs[False]), np.concatenate(xs[True])
    xtr, xte = _zscore(xtr, xte)
    return dict(x_train=xtr, y_train=np.concatenate(ys[False]).astype(np.int64), x_test=xte,
                y_test=np.concatenate(ys[True]).astype(np.int64), task="multiclass", n_classes=5, C=3, T=3000,
                fs=100, classes=["W", "N1", "N2", "N3", "REM"],
                meta=f"Sleep-EDF SC, {nrec[False]} train / {nrec[True]} test recordings, subject-disjoint")


def _build_ecog(sub="01", feat="gpt2-xl", fs=64, pre=0.5, post=1.5):
    """Podcast ECoG (OpenNeuro ds005574): high-gamma envelope, epochs [-0.5, +1.5] s around each word onset,
    resampled to 64 Hz (T=128). Target: the word's contextual embedding (gpt2-xl layer 24 of 48, token-averaged per word, PCA-50).
    Split: contiguous blocks (last 20% of the story = test) so neighbouring words don't leak."""
    import h5py, mne, pandas as pd
    mne.set_log_level("ERROR")
    base = DATA / "ecog"
    raw = mne.io.read_raw_fif(next((base / "derivatives" / "ecogprep" / f"sub-{sub}" / "ieeg").glob("*highgamma*")),
                              preload=True)
    raw.resample(fs)
    sig = raw.get_data().astype(np.float32)
    tr = pd.read_csv(base / "stimuli" / feat / "transcript.tsv", sep="\t")
    with h5py.File(base / "stimuli" / feat / "features.hdf5") as h:
        key = "layer-24" if "layer-24" in h else list(h.keys())[0]        # middle GPT-2-XL layer (of 48)
        Et = np.asarray(h[key]).astype(np.float32)
    # token rows -> one example per word: mean of the word's token embeddings, the word's onset
    g = tr.groupby("word_idx", sort=True)
    on = g["start"].first().values
    E = np.stack([Et[ix].mean(0) for ix in g.indices.values()])
    keep = [i for i, t in enumerate(on) if np.isfinite(t) and int((t - pre) * fs) >= 0 and int((t + post) * fs) <= sig.shape[1]]
    T = int(round((pre + post) * fs))
    X = np.stack([sig[:, int(round((on[i] - pre) * fs)): int(round((on[i] - pre) * fs)) + T] for i in keep])
    E = E[keep]
    n_tr = int(0.8 * len(X))
    from sklearn.decomposition import PCA
    pca = PCA(50, random_state=0).fit(E[:n_tr])
    Z = pca.transform(E).astype(np.float32)
    xtr, xte = _zscore(X[:n_tr], X[n_tr:])
    return dict(x_train=xtr, y_train=Z[:n_tr], x_test=xte, y_test=Z[n_tr:], task="embedding", n_classes=50,
                C=X.shape[1], T=T, fs=fs, meta=f"Podcast ECoG sub-{sub}, {feat} PCA-50, contiguous 80/20 split")


def _grab_one(path):
    import wfdb
    from scipy.signal import decimate
    sig, f = wfdb.rdsamp(path)
    keep = [i for i, n in enumerate(f["sig_name"]) if not n.startswith("U")]      # 16 forearm + 12 wrist
    x = decimate(sig[:, keep].T.astype(np.float64), 2, axis=1, zero_phase=True).astype(np.float32)  # 2048 -> 1024 Hz
    # values are in mV (|x| << 65504): fp16 is safe without rescaling, and no per-trial scaling (amplitude is informative)
    return np.stack([x[:, 1024 + k * 512: 1024 + (k + 1) * 512] for k in range(7)]).astype(np.float16)


def _build_grabmyo():
    """GRABMyo 1.1.0: 43 participants x 3 sessions (days) x 17 gestures (16 + rest) x 7 trials, 28 EMG channels.
    1024 Hz, 0.5 s windows (T=512) from the 1.0-4.5 s steady segment of each trial.
    Split: sessions 1-2 train, session 3 test (new day, electrodes re-donned): cross-session gesture recognition."""
    import glob, re
    from multiprocessing import Pool
    base = next((DATA / "grabmyo").glob("gesture-recognition-*"))
    files = sorted(glob.glob(str(base / "Session*" / "*" / "*.hea")))
    meta = [tuple(int(v) for v in re.search(r"session(\d+)_participant(\d+)_gesture(\d+)_trial(\d+)", f).groups()) for f in files]
    with Pool(12) as p:
        segs = p.map(_grab_one, [f[:-4] for f in files], chunksize=16)
    X = np.concatenate(segs)                                          # (n_files*7, 28, 512)
    rep = np.repeat(np.array(meta), 7, axis=0)
    y = rep[:, 2] - 1
    te = rep[:, 0] == 3
    xtr, xte = _zscore(X[~te], X[te])
    return dict(x_train=xtr, y_train=y[~te].astype(np.int64), x_test=xte, y_test=y[te].astype(np.int64),
                task="multiclass", n_classes=17, C=28, T=512, fs=1024,
                meta=f"GRABMyo 1.1.0, {len(files)} trials, sessions 1-2 train / 3 test (cross-day)")


BUILDERS = {"ptbxl": _build_ptbxl, "sleepedf": _build_sleepedf, "grabmyo": _build_grabmyo}
for _s in ["01", "02", "03", "04", "05", "06", "07", "08", "09"]:
    BUILDERS[f"ecog{_s}"] = (lambda s=_s: _build_ecog(s))


def load(name):
    return _cached(name, BUILDERS[name])


if __name__ == "__main__":
    import sys
    for n in sys.argv[1:]:
        d = load(n)
        print(n, {k: getattr(v, "shape", v) for k, v in d.items()})
