"""Diagnostic: why does the learned fidelity codec plateau (single-trial MSE ~0.75)?
Vary latent channels, width, epochs, lr at fixed lambda; report bpp + single MSE."""
import sys, time, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import nzlab as L
d = L.load_dataset("sub-01", holdout=False, extra_views=False)
xs = d["views"]["single"][0][:4000]
for c_lat, hid, ep, lr, lam in [(32,128,20,2e-3,0.005),(128,128,20,2e-3,0.005),(128,128,20,1e-3,0.0005),(256,192,20,1e-3,0.0005)]:
    L.seed_all(0); t=time.time()
    m = L.Codec(c_lat=c_lat, hidden=hid)
    for k in range(4):
        m = L.train_codec(m, d, lam, (), ep//4, lr=lr, seed=k)
        xh, b = L.reconstruct(m, xs)
        print(f"c_lat={c_lat} h={hid} lr={lr} lam={lam} ep={(k+1)*ep//4} bpp={b.mean():.3f} mse1={((xh-xs)**2).mean():.3f} ({time.time()-t:.0f}s)", flush=True)
