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
    python scripts/make_demo_video.py --scenario crack --out runs/videos/crack_demo.mp4
    python scripts/make_demo_video.py --scenario shear-band --checkpoint checkpoints/displacement_net_v5.pt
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


def crop_reference(reference: np.ndarray, size: int, pad: int) -> np.ndarray:
    padded = size + 2 * pad
    h, w = reference.shape
    if h < padded or w < padded:
        raise ValueError(f"reference image {reference.shape} is too small for a {size}px crop with {pad}px margin")
    top, left = (h - padded) // 2, (w - padded) // 2  # image center, away from vignetted / labelled borders
    return reference[top:top + padded, left:left + padded]


def random_scenario(shape, max_disp_px, length_scale_px, crack, rng):
    """Training-style field (smooth random + shear band [+ crack]) scaled linearly with load."""
    u, v = smooth_random_field(shape, max_disp_px, length_scale_px, rng)
    u, v = inject_shear_band(u, v, rng, band_prob=1.0, magnitude_px=0.15 * max_disp_px)
    if crack:
        u, v = inject_crack(u, v, rng, crack_prob=1.0, jump_px=0.1 * max_disp_px)
    return lambda load: (load * u, load * v, None)


def _tension_background(xx, yy, load, rng_params):
    """Uniform tensile test: rigid shift + vertical stretch + Poisson contraction, all growing with load."""
    shift_x, shift_y, eyy, nu = rng_params
    cx, cy = xx.mean(), yy.mean()
    u = load * (shift_x - nu * eyy * (xx - cx))
    v = load * (shift_y + eyy * (yy - cy))
    return u, v


def crack_scenario(shape, opening_px, rng):
    """A mode-I crack that grows in from the left edge and opens under vertical tension.

    The crack tip advances from 15 % to 80 % of the width with load; the
    opening is largest at the mouth and closes as sqrt(distance) toward the
    tip (the classical crack-tip profile), so strain concentrates there.
    Pixels whose material has pulled apart (the opened gap) are returned as a
    mask: the camera sees a dark gap there and displacement is undefined.
    """
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    theta = np.deg2rad(rng.uniform(-12, 12))
    yc = h / 2 + rng.uniform(-0.1, 0.1) * h
    t = xx * np.cos(theta) + (yy - yc) * np.sin(theta)        # along the crack, 0 at the left edge
    n = -xx * np.sin(theta) + (yy - yc) * np.cos(theta)       # signed distance from the crack line
    side = np.where(n >= 0, 1.0, -1.0)
    bg = (rng.uniform(-3, 3), rng.uniform(2, 6), 0.01, 0.3)
    length = t.max()

    def field(load):
        tip = length * (0.15 + 0.65 * load)
        delta = load * opening_px * np.sqrt(np.clip(1.0 - t / tip, 0.0, 1.0))
        # The faces separate by delta; the opening displacement fades with
        # distance from the crack (decay length ~1/3 of the field), so the
        # material far from the crack is not dragged along with it.
        half = side * delta / 2 * np.exp(-np.abs(n) / (0.35 * h))
        u_bg, v_bg = _tension_background(xx, yy, load, bg)
        u = u_bg - np.sin(theta) * half
        v = v_bg + np.cos(theta) * half
        # Backward-warp source of each current pixel; if it lies on the other
        # side of the crack, the pixel sits inside the opened gap.
        sx, sy = xx - u, yy - v
        n_src = -sx * np.sin(theta) + (sy - yc) * np.cos(theta)
        gap = (delta > 0.05) & (np.sign(n_src) != side)
        return u.astype(np.float32), v.astype(np.float32), gap

    return field


def shear_band_scenario(shape, slip_px, rng, width_px=5.0):
    """A narrow diagonal band across which the material slips, under vertical tension."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    theta = np.deg2rad(rng.choice([-1, 1]) * rng.uniform(30, 50))
    cx, cy = w / 2, h / 2
    n = -(xx - cx) * np.sin(theta) + (yy - cy) * np.cos(theta)
    profile = np.tanh(n / width_px)
    bg = (rng.uniform(-3, 3), rng.uniform(2, 6), 0.006, 0.3)

    def field(load):
        u_bg, v_bg = _tension_background(xx, yy, load, bg)
        s = load * slip_px / 2 * profile
        return (u_bg + s * np.cos(theta)).astype(np.float32), (v_bg + s * np.sin(theta)).astype(np.float32), None

    return field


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
    ap.add_argument("--scenario", choices=["random", "crack", "shear-band"], default="random",
                    help="random: training-style smooth field; crack: a crack grows and opens under tension "
                         "(visible gap); shear-band: material slips across a narrow diagonal band")
    ap.add_argument("--crack", action="store_true", help="(random scenario) add a displacement discontinuity")
    ap.add_argument("--crack-opening-px", type=float, default=14.0, help="(crack) opening at the mouth at 100%% load")
    ap.add_argument("--slip-px", type=float, default=12.0, help="(shear-band) total slip across the band at 100%% load")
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
    is_strain_model = getattr(model, "predict_strain", False)
    max_disp = args.max_disp_px if args.max_disp_px is not None else 0.7 * float(model.max_disp_px)

    reference = load_grayscale(repo_path(args.reference))
    pad = int(np.ceil(max(max_disp, 20.0))) + 8
    crop = crop_reference(reference, args.size, pad)
    if args.scenario == "crack":
        field = crack_scenario(crop.shape, args.crack_opening_px, rng)
    elif args.scenario == "shear-band":
        field = shear_band_scenario(crop.shape, args.slip_px, rng)
    else:
        field = random_scenario(crop.shape, max_disp, args.length_scale_px, args.crack, rng)
    inner = (slice(pad, pad + args.size), slice(pad, pad + args.size))
    noisy = lambda img: np.clip(img + rng.normal(scale=args.noise, size=img.shape), 0, 1).astype(np.float32)
    I0 = noisy(crop)[inner]

    # Fixed color limits (from the 100 %-load truth) so the growing deformation is visible.
    u_full, v_full, _ = field(1.0)
    u_full, v_full = u_full[inner], v_full[inner]
    strain_full = displacement_to_strain(u_full, v_full, smoothing_px=args.strain_smoothing_px)
    lim = lambda a, q=100: float(np.percentile(np.abs(a), q)) or 1.0
    ulim, vlim = lim(u_full), lim(v_full)
    # 99th percentile: a crack's strain spike would otherwise wash out everything else
    exx_lim, eyy_lim = lim(strain_full["exx"], 99) * 1e6, lim(strain_full["eyy"], 99) * 1e6
    err_lim = max(2.0, 0.25 * max(ulim, vlim))

    rows = 4 if is_strain_model else 3
    fig = plt.figure(figsize=(16, 11.5 if rows == 3 else 15.0), dpi=100)
    gs = fig.add_gridspec(rows, 4, hspace=0.32, wspace=0.45)
    axes = [[fig.add_subplot(gs[r, c]) for c in range(4)] for r in range(rows)]
    ax_trace = axes[rows - 1][3]

    def panel(ax, data, title, cmap, vmin, vmax):
        im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        return im

    z = np.zeros((args.size, args.size), dtype=np.float32)
    err_cmap = matplotlib.colormaps["magma"].copy()
    err_cmap.set_bad("0.6")  # gray where displacement is undefined (opened crack gap)
    cnn_strain_label = "CNN direct" if is_strain_model else "CNN"
    ims = {
        "I0": panel(axes[0][0], I0, "reference I0", "gray", 0, 1),
        "I1": panel(axes[0][1], I0, "current I1", "gray", 0, 1),
        "u_gt": panel(axes[0][2], z, "u ground truth (px)", "coolwarm", -ulim, ulim),
        "u_cnn": panel(axes[0][3], z, "u CNN (px)", "coolwarm", -ulim, ulim),
        "v_gt": panel(axes[1][0], z, "v ground truth (px)", "coolwarm", -vlim, vlim),
        "v_cnn": panel(axes[1][1], z, "v CNN (px)", "coolwarm", -vlim, vlim),
        "err": panel(axes[1][2], z, "|CNN - truth| error (px; gap excluded)" if args.scenario == "crack"
                     else "|CNN - truth| end-point error (px)", err_cmap, 0, err_lim),
        "exx_gt": panel(axes[1][3], z, f"εxx truth (µε, σ={args.strain_smoothing_px:g}px)", "RdBu_r", -exx_lim, exx_lim),
        "exx_cnn": panel(axes[2][0], z, f"εxx {cnn_strain_label} (µε, σ={args.strain_smoothing_px:g}px)", "RdBu_r", -exx_lim, exx_lim),
        "eyy_gt": panel(axes[2][1], z, f"εyy truth (µε, σ={args.strain_smoothing_px:g}px)", "RdBu_r", -eyy_lim, eyy_lim),
        "eyy_cnn": panel(axes[2][2], z, f"εyy {cnn_strain_label} (µε, σ={args.strain_smoothing_px:g}px)", "RdBu_r", -eyy_lim, eyy_lim),
    }
    if is_strain_model:
        ims["exx_cnn_derived"] = panel(axes[2][3], z, "εxx CNN derived (∇ of CNN u,v)", "RdBu_r", -exx_lim, exx_lim)
        ims["eyy_cnn_derived"] = panel(axes[3][0], z, "εyy CNN derived (∇ of CNN u,v)", "RdBu_r", -eyy_lim, eyy_lim)
        axes[3][1].axis("off")
        axes[3][2].axis("off")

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
            u_gt, v_gt, gap = field(load)
            I1_clean = warp_image(crop, u_gt, v_gt)
            if gap is not None:
                I1_clean[gap] = 0.03  # the opened crack: no material, the camera sees a dark gap
            I1 = noisy(I1_clean)[inner]
            u_gt, v_gt = u_gt[inner], v_gt[inner]
            gap = gap[inner] if gap is not None else np.zeros(u_gt.shape, dtype=bool)

            x = torch.from_numpy(np.stack([I0, I1]))[None].float().to(device)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred = model(x)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            rt_ms = (time.perf_counter() - t0) * 1000
            if is_strain_model:
                pred_disp, pred_strain = pred
                pred_strain = pred_strain[0].cpu().numpy()
            else:
                pred_disp = pred
            u_p, v_p = pred_disp[0, 0].cpu().numpy(), pred_disp[0, 1].cpu().numpy()

            err = np.hypot(u_p - u_gt, v_p - v_gt)
            err[gap] = np.nan
            s_gt = displacement_to_strain(u_gt, v_gt, smoothing_px=args.strain_smoothing_px)
            s_derived = displacement_to_strain(u_p, v_p, smoothing_px=args.strain_smoothing_px)
            s_cnn = {"exx": pred_strain[0], "eyy": pred_strain[1]} if is_strain_model else s_derived

            frame_data = [("I1", I1), ("u_gt", u_gt), ("u_cnn", u_p), ("v_gt", v_gt), ("v_cnn", v_p),
                          ("err", err), ("exx_gt", s_gt["exx"] * 1e6), ("exx_cnn", s_cnn["exx"] * 1e6),
                          ("eyy_gt", s_gt["eyy"] * 1e6), ("eyy_cnn", s_cnn["eyy"] * 1e6)]
            if is_strain_model:
                frame_data += [("exx_cnn_derived", s_derived["exx"] * 1e6), ("eyy_cnn_derived", s_derived["eyy"] * 1e6)]
            for key, data in frame_data:
                ims[key].set_data(data)
            axes[0][1].set_title(f"current I1  (load {100 * load:.0f}%)", fontsize=11)

            loads.append(100 * load); epes.append(float(np.nanmean(err))); rts.append(rt_ms)
            line_epe.set_data(loads, epes); line_rt.set_data(loads, rts)
            ax_trace.set_ylim(0, max(1.0, 1.15 * max(epes)))
            ax_rt.set_ylim(0, 1.3 * max(rts))

            suptitle.set_text(
                f"AI-DIC on a synthetic loaded test ({args.scenario})  |  frame {k + 1}/{args.frames}  |  "
                f"max true displacement {np.hypot(u_gt, v_gt).max():.1f} px  |  "
                f"mean error {np.nanmean(err):.2f} px  |  CNN {rt_ms:.1f} ms/frame on {device}\n"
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
