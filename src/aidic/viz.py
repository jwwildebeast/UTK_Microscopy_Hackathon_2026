import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def overlay_field(image: np.ndarray, field: np.ndarray, cmap: str = "coolwarm", alpha: float = 0.5) -> np.ndarray:
    base = np.clip(image, 0.0, 1.0).astype(np.float32)
    base_rgb = np.repeat(base[..., None], 3, axis=2)

    valid = np.isfinite(field)
    out_rgb = base_rgb.copy()
    if np.any(valid):
        vmin = np.nanmin(field)
        vmax = np.nanmax(field)
        if vmax - vmin < 1e-12:
            vmax = vmin + 1e-12
        norm = np.clip((field - vmin) / (vmax - vmin), 0.0, 1.0)
        colormap = matplotlib.colormaps[cmap]
        colored = colormap(norm)[..., :3]
        blended = alpha * colored + (1 - alpha) * base_rgb
        out_rgb = np.where(valid[..., None], blended, base_rgb)

    return (np.clip(out_rgb, 0.0, 1.0) * 255).astype(np.uint8)


def plot_dic_result(image0, image1, u, v, strain: dict, confidence: np.ndarray, runtime_ms: float, title: str | None = None):
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    panels = [
        (image0, "I0", "gray"),
        (image1, "I1", "gray"),
        (u, "u (px)", "coolwarm"),
        (v, "v (px)", "coolwarm"),
        (strain["exx"], "exx", "coolwarm"),
        (strain["eyy"], "eyy", "coolwarm"),
        (strain["exy"], "exy", "coolwarm"),
        (confidence, "confidence", "viridis"),
    ]
    for ax, (data, label, cmap) in zip(axes.ravel(), panels):
        im = ax.imshow(data, cmap=cmap)
        ax.set_title(label)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046)

    fig.suptitle(title or f"runtime: {runtime_ms:.2f} ms")
    fig.tight_layout()
    return fig
