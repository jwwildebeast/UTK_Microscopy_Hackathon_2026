import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from aidic.calibration import to_physical_displacement
from aidic.strain import principal_strains, von_mises_strain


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


def plot_dic_result(
    image0,
    image1,
    u,
    v,
    strain: dict,
    confidence: np.ndarray,
    runtime_ms: float,
    title: str | None = None,
    pixel_size: float | None = None,
    *,
    confidence_label: str = "confidence",
):
    e1, e2 = principal_strains(strain["exx"], strain["eyy"], strain["exy"])
    von_mises = von_mises_strain(strain["exx"], strain["eyy"], strain["exy"])

    panels = [
        (image0, "I0", "gray"),
        (image1, "I1", "gray"),
        (u, "u (px)", "coolwarm"),
        (v, "v (px)", "coolwarm"),
        (strain["exx"], "exx", "coolwarm"),
        (strain["eyy"], "eyy", "coolwarm"),
        (strain["exy"], "exy", "coolwarm"),
        (confidence, confidence_label, "viridis"),
        (e1, "e1 (principal)", "coolwarm"),
        (e2, "e2 (principal)", "coolwarm"),
        (von_mises, "von Mises strain", "viridis"),
    ]
    if pixel_size is not None:
        u_um, v_um = to_physical_displacement(u, v, pixel_size)
        panels.append((u_um, "u (µm)", "coolwarm"))
        panels.append((v_um, "v (µm)", "coolwarm"))

    n_cols = 4
    n_rows = -(-len(panels) // n_cols)  # ceil division
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
    axes_flat = axes.ravel()
    for ax, (data, label, cmap) in zip(axes_flat, panels):
        im = ax.imshow(data, cmap=cmap)
        ax.set_title(label)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046)
    for ax in axes_flat[len(panels):]:
        ax.axis("off")

    fig.suptitle(title or f"runtime: {runtime_ms:.2f} ms")
    fig.tight_layout()
    return fig


_STRAIN_FIELDS = {"exx", "eyy", "exy", "e1 (principal)", "e2 (principal)", "von Mises strain"}


def dic_field_summary(u, v, strain: dict, confidence: np.ndarray, pixel_size: float | None = None) -> list[dict]:
    """Summary statistics for every field plot_dic_result draws, in the same order.

    Displacements are in px (and µm when pixel_size is given), strains in
    microstrain (µε = 1e-6), confidence is unitless.
    """
    e1, e2 = principal_strains(strain["exx"], strain["eyy"], strain["exy"])
    von_mises = von_mises_strain(strain["exx"], strain["eyy"], strain["exy"])
    fields = [
        ("u", u, "px"),
        ("v", v, "px"),
        ("exx", strain["exx"], None),
        ("eyy", strain["eyy"], None),
        ("exy", strain["exy"], None),
        ("confidence", confidence, "-"),
        ("e1 (principal)", e1, None),
        ("e2 (principal)", e2, None),
        ("von Mises strain", von_mises, None),
    ]
    if pixel_size is not None:
        u_um, v_um = to_physical_displacement(u, v, pixel_size)
        fields += [("u", u_um, "µm"), ("v", v_um, "µm")]

    rows = []
    for name, data, unit in fields:
        values = np.asarray(data, dtype=np.float64)
        if name in _STRAIN_FIELDS:
            values = values * 1.0e6
            unit = "µε"
        values = values[np.isfinite(values)]
        p5, median, p95 = np.percentile(values, [5, 50, 95])
        rows.append({
            "field": name, "unit": unit,
            "min": float(values.min()), "p5": float(p5), "median": float(median),
            "mean": float(values.mean()), "p95": float(p95), "max": float(values.max()),
            "std": float(values.std()),
        })
    return rows


def format_field_summary(rows: list[dict]) -> str:
    """Render dic_field_summary rows as a fixed-width text table."""
    stats = ["min", "p5", "median", "mean", "p95", "max", "std"]
    # 5 significant digits switches to exponent notation for huge or tiny
    # values (e.g. noisy per-pixel strain), so columns never run together.
    header = f"{'field':<18}{'unit':>5}" + "".join(f" {s:>11}" for s in stats)
    lines = [header, "-" * len(header)]
    for r in rows:
        lines.append(f"{r['field']:<18}{r['unit']:>5}" + "".join(f" {r[s]:>11.5g}" for s in stats))
    return "\n".join(lines)
