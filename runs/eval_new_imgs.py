"""Evaluate the AI-DIC CNN vs the classical FFT baseline on new_imgs/Corum_DIC_{Before,After}.tif.

There is no ground truth for this pair, so the classical correlation (a different,
non-learned method) is the reference. Outputs go to runs/new_imgs/.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import zoom

from aidic.classical import correlate_grid
from aidic.io_utils import load_grayscale
from aidic.model import load_checkpoint
from aidic.pipeline import process_frame
from aidic.strain import displacement_to_strain
from aidic.viz import plot_dic_result

import matplotlib.pyplot as plt

CKPT = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/displacement_net.pt"
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "runs/new_imgs")
OUT.mkdir(parents=True, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
STEP, SUBSET, SEARCH = 32, 64, 24  # search=24 > the ~18 px max |v| seen on this pair

ref_full = load_grayscale("new_imgs/Corum_DIC_Before.tif")
cur_full = load_grayscale("new_imgs/Corum_DIC_After.tif")

# Exclude the dark specimen-holder borders; ROI size is a multiple of 16 for the CNN.
y0, x0 = 160, 160
H, W = 1728, 2128
ref = ref_full[y0:y0 + H, x0:x0 + W]
cur = cur_full[y0:y0 + H, x0:x0 + W]


def affine_fit(pts, u, v):
    """Least-squares u = a0 + a1 x + a2 y (same for v): gives the mean strain tensor."""
    A = np.c_[np.ones(len(pts)), pts[:, 0], pts[:, 1]]
    cu, *_ = np.linalg.lstsq(A, u, rcond=None)
    cv, *_ = np.linalg.lstsq(A, v, rcond=None)
    res = np.sqrt((u - A @ cu) ** 2 + (v - A @ cv) ** 2)
    return {
        "exx": float(cu[1]), "eyy": float(cv[2]), "exy": float(0.5 * (cu[2] + cv[1])),
        "rigid_u_px": float(cu[0]), "rigid_v_px": float(cv[0]),
        "residual_rms_px": float(np.sqrt(np.mean(res ** 2))),
    }


def stats(x):
    return {k: float(f(x)) for k, f in [("min", np.min), ("median", np.median), ("max", np.max), ("mean", np.mean)]}


report = {"checkpoint": CKPT, "device": DEV, "roi": [y0, x0, H, W],
          "classical_params": {"step": STEP, "subset": SUBSET, "search": SEARCH}}

# 1. Classical reference over the full ROI
cl = correlate_grid(ref, cur, step=STEP, subset=SUBSET, search=SEARCH)
pts = cl["points"]
report["classical"] = {"n_points": int(len(pts)), "elapsed_ms": cl["elapsed_ms"],
                       "u": stats(cl["u"]), "v": stats(cl["v"]), "confidence": stats(cl["confidence"]),
                       "affine": affine_fit(pts, cl["u"], cl["v"])}

# 2. CNN over the full ROI in one forward pass (fully convolutional)
model = load_checkpoint(CKPT, device=DEV).eval()
x = torch.from_numpy(np.stack([ref, cur]))[None].float().to(DEV)
with torch.no_grad():
    model(x[..., :256, :256])  # warm-up
    if DEV == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    pred = model(x)
    if DEV == "cuda":
        torch.cuda.synchronize()
    cnn_ms = (time.perf_counter() - t) * 1000
u_cnn, v_cnn = pred[0, 0].cpu().numpy(), pred[0, 1].cpu().numpy()

# Compare at classical grid points, averaging the CNN over the same subset window
# (classical returns one displacement per subset, so this is the fair comparison).
h = SUBSET // 2
uc = np.array([u_cnn[y - h:y + h, x - h:x + h].mean() for x, y in pts])
vc = np.array([v_cnn[y - h:y + h, x - h:x + h].mean() for x, y in pts])
du, dv = uc - cl["u"], vc - cl["v"]
epe = np.hypot(du, dv)
report["cnn_full_roi"] = {
    "forward_ms": cnn_ms, "u": stats(u_cnn), "v": stats(v_cnn),
    "saturation_frac_|disp|>29px": float(np.mean((np.abs(u_cnn) > 29) | (np.abs(v_cnn) > 29))),
    "vs_classical": {"bias_u_px": float(du.mean()), "bias_v_px": float(dv.mean()),
                     "mae_u_px": float(np.abs(du).mean()), "mae_v_px": float(np.abs(dv).mean()),
                     "epe_mean_px": float(epe.mean()), "epe_median_px": float(np.median(epe)),
                     "epe_p95_px": float(np.percentile(epe, 95)),
                     "frac_points_within_1px": float(np.mean(epe < 1.0)),
                     "frac_points_within_2px": float(np.mean(epe < 2.0))},
    "affine": affine_fit(pts, uc, vc),
}

# Figure: full-field comparison
ny, nx = len(np.unique(pts[:, 1])), len(np.unique(pts[:, 0]))
g = lambda a: a.reshape(ny, nx)
ext = [pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].max(), pts[:, 1].min()]
fig, ax = plt.subplots(3, 3, figsize=(16, 13))
for row, (name, c_val, n_val) in enumerate([("u", cl["u"], uc), ("v", cl["v"], vc)]):
    lo, hi = min(c_val.min(), n_val.min()), max(c_val.max(), n_val.max())
    for col, (data, title) in enumerate([(g(c_val), f"classical {name} (px)"),
                                         (u_cnn if name == "u" else v_cnn, f"CNN {name} (px, dense)"),
                                         (g(n_val - c_val), f"CNN - classical {name} (px)")]):
        kw = dict(cmap="coolwarm")
        if col < 2:
            kw.update(vmin=lo, vmax=hi)
        else:
            m = np.abs(data).max(); kw.update(vmin=-m, vmax=m, cmap="PuOr")
        im = ax[row, col].imshow(data, extent=ext if col != 1 else None, **kw)
        ax[row, col].set_title(title); fig.colorbar(im, ax=ax[row, col], fraction=0.046)
im = ax[2, 0].imshow(g(cl["confidence"]), extent=ext, cmap="viridis"); ax[2, 0].set_title("classical confidence")
fig.colorbar(im, ax=ax[2, 0], fraction=0.046)
ax[2, 1].scatter(cl["v"], vc, s=4, alpha=.5, label="v"); ax[2, 1].scatter(cl["u"], uc, s=4, alpha=.5, label="u")
lim = [min(cl["u"].min(), uc.min()) - 1, max(cl["v"].max(), vc.max()) + 1]
ax[2, 1].plot(lim, lim, "k--", lw=1); ax[2, 1].set_xlabel("classical (px)"); ax[2, 1].set_ylabel("CNN (px)")
ax[2, 1].legend(); ax[2, 1].set_title("CNN vs classical at grid points")
ax[2, 2].hist(epe, bins=50); ax[2, 2].set_title("end-point disagreement (px)")
fig.suptitle(f"Corum_DIC Before->After  |  CNN full-ROI forward {cnn_ms:.1f} ms ({DEV}), classical {cl['elapsed_ms']:.0f} ms")
fig.tight_layout(); fig.savefig(OUT / "full_field_comparison.png", dpi=80); plt.close(fig)

# 3. The documented process_frame path (CNN + confidence/fallback + strain) on a 512 center crop
cy, cx = (ref_full.shape[0] - 512) // 2, (ref_full.shape[1] - 512) // 2
r512, c512 = ref_full[cy:cy + 512, cx:cx + 512], cur_full[cy:cy + 512, cx:cx + 512]
process_frame(model, DEV, r512, c512, step=STEP, subset=SUBSET, search=SEARCH)  # warm-up
res = process_frame(model, DEV, r512, c512, step=STEP, subset=SUBSET, search=SEARCH)
fb = res["confidence_grid"]
report["process_frame_center512"] = {
    "runtime_ms": res["runtime_ms"], "u_mean": float(res["u"].mean()), "v_mean": float(res["v"].mean()),
    "confidence": stats(fb["confidence"]), "fallback_frac@0.5": float(fb["fallback_mask"].mean()),
}
fr, fc = len(np.unique(fb["points"][:, 1])), len(np.unique(fb["points"][:, 0]))
conf_dense = zoom(fb["confidence"].reshape(fr, fc), (512 / fr, 512 / fc), order=1)
fig = plot_dic_result(r512, c512, res["u"], res["v"], res["strain"], conf_dense, runtime_ms=res["runtime_ms"],
                      title=f"Corum_DIC center 512x512 — process_frame {res['runtime_ms']:.1f} ms")
fig.savefig(OUT / "process_frame_center512.png", dpi=70, bbox_inches="tight"); plt.close(fig)

(OUT / "report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
