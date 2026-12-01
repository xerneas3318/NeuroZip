"""Why did the 1,654-way category-classifier judge have no effect?
Hypothesis: it memorizes the training epochs, so CE on (reconstructions of) training
epochs is ~0 and its input-gradient is negligible next to the MSE term.
Measures train accuracy/CE and per-term input-gradient norms on codec outputs."""
import sys, torch, torch.nn.functional as F
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import nzlab as L
d = L.load_dataset("sub-01", holdout=False, extra_views=False)
cls = L.train_train_classifier(d, epochs=6, seed=400)
att = L.train_judge(L.make_attn_judge(63), d, "img", 12, seed=0)
codec = L.Codec().to(L.DEV); codec.load_state_dict(torch.load(L.CKPT / "rd" / "sub-01_s0" / "fid_0.05.pt", map_location=L.DEV)); codec.eval()
idx = torch.randperm(d["x_train"].shape[0])[:2048]
x = L.getx(d, idx); y = d["y_train"][idx.to(L.DEV)]
with torch.no_grad():
    xh = codec.decode(torch.round(codec.encode(x)))
    acc_raw = (cls(x).argmax(-1) == y).float().mean().item()
    acc_rec = (cls(xh).argmax(-1) == y).float().mean().item()
out = {"train_acc_raw": acc_raw, "train_acc_recon": acc_rec}
for name, fn in [("mse", lambda z: F.mse_loss(z, x)),
                 ("cls_ce_x0.3", lambda z: 0.3 * F.cross_entropy(cls(z), y)),
                 ("img_cos_x3", lambda z: 3 * (1 - F.cosine_similarity(att(z), F.normalize(d["t_img"][idx.to(L.DEV)], dim=-1))).mean())]:
    z = xh.clone().requires_grad_(True)
    l = fn(z); l.backward()
    out[f"{name}_loss"] = l.item(); out[f"{name}_grad_norm"] = z.grad.norm().item()
print(out)
L.save_json(out, L.RESULTS / "diag_cls_gradient.json")
