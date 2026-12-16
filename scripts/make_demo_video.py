"""Render an MP4 of the CNN tracking a synthetic, progressively loaded "mechanical test".

A single deformation field (smooth random field + a shear band, and optionally a
crack -- the same generators the training data uses) is scaled from 0 to 100 %
"load" over the frames. Each frame warps a real reference image by that field
and adds fresh camera noise; the CNN then predicts the displacement from the
(reference, current) pair. Because the data is synthetic, the ground truth is
known exactly, so every frame shows truth vs. prediction vs. error, plus a
running error and per-frame runtime trace.

Usage (from anywhere):
    python scripts/make_demo_video.py
    python scripts/make_demo_video.py --checkpoint checkpoints/displacement_net_corum.pt \\
        --reference new_imgs/Corum_DIC_Before.tif --crack --out runs/videos/corum_demo.mp4
"""
import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FFMpegWriter

from aidic.device import default_device
from aidic.io_utils import load_grayscale
from aidic.model import load_checkpoint
from aidic.strain import displacement_to_strain
from aidic.synth import inject_crack, inject_shear_band, smooth_random_field, warp_image

REPO_ROOT = Path(__file__).resolve().parents[1]


def repo_path(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() or path.exists() else REPO_ROOT / path


def build_test(reference: np.ndarray, size: int, max_disp_px: float, length_scale_px: float,
               crack: bool, rng: np.random.Generator):
    """Reference crop plus the full-load displacement field, with a margin so warping never samples outside real image content."""
    pad = int(np.ceil(max_disp_px)) + 8
    padded = size + 2 * pad
    h, w = reference.shape
    if h < padded or w < padded:
        raise ValueError(f"reference image {reference.shape} is too small for a {size}px crop with {pad}px margin")
    # Center of the image, away from vignetted / labelled borders.
    top, left = (h - padded) // 2, (w - padded) // 2
    crop = reference[top:top + padded, left:left + padded]

    u, v = smooth_random_field(crop.shape, max_disp_px, length_scale_px, rng)
    u, v = inject_shear_band(u, v, rng, band_prob=1.0, magnitude_px=0.15 * max_disp_px)
    if crack:
        u, v = inject_crack(u, v, rng, crack_prob=1.0, jump_px=0.1 * max_disp_px)
    return crop, u, v, pad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="checkpoints/displacement_net.pt")
    ap.add_argument("--reference", default="AI_DIC/Referenz oben.tif", help="real image used as the speckle pattern")
    ap.add_argument("--out", default="runs/videos/aidic_synthetic_demo.mp4")
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--size", type=int, default=512, help="crop size in px (multiple of 16)")
    ap.add_argument("--max-disp-px", type=float, default=None,
                    help="displacement at 100%% load (default: 70%% of the checkpoint's max_disp_px)")
    ap.add_argument("--length-scale-px", type=float, default=80.0)
    ap.add_argument("--crack", action="store_true", help="add a displacement discontinuity (crack)")
    ap.add_argument("--noise", type=float, default=0.01, help="camera noise std per frame (image range 0-1)")
    ap.add_argument("--strain-smoothing-px", type=float, default=16.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    if args.size % 16:
        raise SystemExit("--size must be a multiple of 16 (the CNN downsamples 4x by stride 2)")
    device = args.device or default_device()
    rng = np.random.default_rng(args.seed)

    model = load_checkpoint(repo_path(args.checkpoint), device=device).eval()
    max_disp = args.max_disp_px if args.max_disp_px is not None else 0.7 * float(model.max_disp_px)

    reference = load_grayscale(repo_path(args.reference))
    crop, u_full, v_full, pad = build_test(reference, args.size, max_disp, args.length_scale_px, args.crack, rng)
    inner = (slice(pad, pad + args.size), slice(pad, pad + args.size))
    noisy = lambda img: np.clip(img + rng.normal(scale=args.noise, size=img.shape), 0, 1).astype(np.float32)
    I0 = noisy(crop)[inner]

    # Fixed color limits (from the 100 %-load truth) so the growing deformation is visible.
    strain_full = displacement_to_strain(u_full[inner], v_full[inner], smoothing_px=args.strain_smoothing_px)
    lim = lambda a: float(np.abs(a).max()) or 1.0
    ulim, vlim = lim(u_full[inner]), lim(v_full[inner])
    exx_lim, eyy_lim = lim(strain_full["exx"]) * 1e6, lim(strain_full["eyy"]) * 1e6
    err_lim = 0.25 * max(ulim, vlim)

    fig = plt.figure(figsize=(16, 11.5), dpi=100)
    gs = fig.add_gridspec(3, 4, hspace=0.32, wspace=0.45)
    axes = [[fig.add_subplot(gs[r, c]) for c in range(4)] for r in range(3)]
    ax_trace = axes[2][3]

    def panel(ax, data, title, cmap, vmin, vmax):
        im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        return im

    z = np.zeros((args.size, args.size), dtype=np.float32)
    ims = {
        "I0": panel(axes[0][0], I0, "reference I0", "gray", 0, 1),
        "I1": panel(axes[0][1], I0, "current I1", "gray", 0, 1),
        "u_gt": panel(axes[0][2], z, "u ground truth (px)", "coolwarm", -ulim, ulim),
        "u_cnn": panel(axes[0][3], z, "u CNN (px)", "coolwarm", -ulim, ulim),
        "v_gt": panel(axes[1][0], z, "v ground truth (px)", "coolwarm", -vlim, vlim),
        "v_cnn": panel(axes[1][1], z, "v CNN (px)", "coolwarm", -vlim, vlim),
        "err": panel(axes[1][2], z, "|CNN - truth| end-point error (px)", "magma", 0, err_lim),
        "exx_gt": panel(axes[1][3], z, f"εxx truth (µε, σ={args.strain_smoothing_px:g}px)", "RdBu_r", -exx_lim, exx_lim),
        "exx_cnn": panel(axes[2][0], z, f"εxx CNN (µε, σ={args.strain_smoothing_px:g}px)", "RdBu_r", -exx_lim, exx_lim),
        "eyy_gt": panel(axes[2][1], z, f"εyy truth (µε, σ={args.strain_smoothing_px:g}px)", "RdBu_r", -eyy_lim, eyy_lim),
        "eyy_cnn": panel(axes[2][2], z, f"εyy CNN (µε, σ={args.strain_smoothing_px:g}px)", "RdBu_r", -eyy_lim, eyy_lim),
    }

    ax_trace.set_title("per-frame error and runtime", fontsize=11)
    ax_trace.set_xlim(0, 100); ax_trace.set_xlabel("load (%)")
    ax_trace.set_ylabel("mean error (px)", color="C0")
    ax_rt = ax_trace.twinx(); ax_rt.set_ylabel("runtime (ms)", color="C3")
    (line_epe,) = ax_trace.plot([], [], "C0-", lw=2)
    (line_rt,) = ax_rt.plot([], [], "C3.", ms=4)
    suptitle = fig.suptitle("", fontsize=14)

    out = repo_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = FFMpegWriter(fps=args.fps, codec="libx264", bitrate=6000, extra_args=["-pix_fmt", "yuv420p"])

    loads, epes, rts = [], [], []
    with writer.saving(fig, str(out), dpi=100), torch.no_grad():
        x_warm = torch.from_numpy(np.stack([I0, I0]))[None].float().to(device)
        model(x_warm)  # warm-up so frame 1's runtime is representative
        for k in range(args.frames):
            load = k / (args.frames - 1)
            u_gt, v_gt = load * u_full, load * v_full
            I1 = noisy(warp_image(crop, u_gt, v_gt))[inner]
            u_gt, v_gt = u_gt[inner], v_gt[inner]

            x = torch.from_numpy(np.stack([I0, I1]))[None].float().to(device)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred = model(x)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            rt_ms = (time.perf_counter() - t0) * 1000
            u_p, v_p = pred[0, 0].cpu().numpy(), pred[0, 1].cpu().numpy()

            err = np.hypot(u_p - u_gt, v_p - v_gt)
            s_gt = displacement_to_strain(u_gt, v_gt, smoothing_px=args.strain_smoothing_px)
            s_p = displacement_to_strain(u_p, v_p, smoothing_px=args.strain_smoothing_px)

            for key, data in [("I1", I1), ("u_gt", u_gt), ("u_cnn", u_p), ("v_gt", v_gt), ("v_cnn", v_p),
                              ("err", err), ("exx_gt", s_gt["exx"] * 1e6), ("exx_cnn", s_p["exx"] * 1e6),
                              ("eyy_gt", s_gt["eyy"] * 1e6), ("eyy_cnn", s_p["eyy"] * 1e6)]:
                ims[key].set_data(data)
            axes[0][1].set_title(f"current I1  (load {100 * load:.0f}%)", fontsize=11)

            loads.append(100 * load); epes.append(float(err.mean())); rts.append(rt_ms)
            line_epe.set_data(loads, epes); line_rt.set_data(loads, rts)
            ax_trace.set_ylim(0, max(1.0, 1.15 * max(epes)))
            ax_rt.set_ylim(0, 1.3 * max(rts))

            suptitle.set_text(
                f"AI-DIC on a synthetic loaded test  |  frame {k + 1}/{args.frames}  |  "
                f"max true displacement {np.hypot(u_gt, v_gt).max():.1f} px  |  "
                f"mean error {err.mean():.2f} px  |  CNN {rt_ms:.1f} ms/frame on {device}\n"
                f"checkpoint: {Path(args.checkpoint).name}   reference: {Path(args.reference).name}"
            )
            writer.grab_frame()
        for _ in range(2 * args.fps):  # hold the final frame for 2 s
            writer.grab_frame()

    print(f"wrote {out}  ({args.frames} frames + 2 s hold at {args.fps} fps)")
    print(f"mean end-point error: first frame {epes[0]:.2f} px, last frame {epes[-1]:.2f} px; "
          f"median CNN runtime {np.median(rts):.1f} ms/frame on {device}")


if __name__ == "__main__":
    main()
