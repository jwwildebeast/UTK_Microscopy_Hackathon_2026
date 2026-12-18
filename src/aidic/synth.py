import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from aidic.strain import displacement_to_strain


def smooth_random_field(
    shape: tuple[int, int], max_disp_px: float, length_scale_px: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    def _field() -> np.ndarray:
        raw = rng.normal(size=shape)
        smoothed = gaussian_filter(raw, sigma=length_scale_px)
        peak = np.abs(smoothed).max()
        if peak < 1e-12:
            return smoothed.astype(np.float32)
        return (smoothed / peak * max_disp_px).astype(np.float32)

    u = _field()
    v = _field()
    return np.clip(u, -max_disp_px, max_disp_px), np.clip(v, -max_disp_px, max_disp_px)


def _random_line_distance(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = rng.uniform(0, w), rng.uniform(0, h)
    dx, dy = rng.normal(size=2)
    norm = np.hypot(dx, dy)
    if norm < 1e-12:
        dx, dy = 1.0, 0.0
    else:
        dx, dy = dx / norm, dy / norm
    return (xx - cx) * dy - (yy - cy) * dx


def inject_shear_band(
    u: np.ndarray, v: np.ndarray, rng: np.random.Generator, band_prob: float = 0.3, magnitude_px: float = 3.0
) -> tuple[np.ndarray, np.ndarray]:
    if rng.random() >= band_prob:
        return u, v
    dist = _random_line_distance(u.shape, rng)
    width = max(2.0, 0.03 * min(u.shape))
    profile = np.exp(-0.5 * (dist / width) ** 2).astype(np.float32)
    angle = rng.uniform(0, 2 * np.pi)
    u2 = u + magnitude_px * profile * np.cos(angle)
    v2 = v + magnitude_px * profile * np.sin(angle)
    return u2.astype(np.float32), v2.astype(np.float32)


def inject_crack(
    u: np.ndarray, v: np.ndarray, rng: np.random.Generator, crack_prob: float = 0.15, jump_px: float = 2.0
) -> tuple[np.ndarray, np.ndarray]:
    if rng.random() >= crack_prob:
        return u, v
    dist = _random_line_distance(u.shape, rng)
    step = (dist > 0).astype(np.float32)
    angle = rng.uniform(0, 2 * np.pi)
    u2 = u + jump_px * step * np.cos(angle)
    v2 = v + jump_px * step * np.sin(angle)
    return u2.astype(np.float32), v2.astype(np.float32)


def warp_image(image: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w = image.shape
    y_grid, x_grid = np.mgrid[0:h, 0:w].astype(np.float32)
    coords = [y_grid - v, x_grid - u]
    return map_coordinates(image, coords, order=1, mode="reflect").astype(np.float32)


def augment_image(
    image: np.ndarray,
    rng: np.random.Generator,
    noise_std_range: tuple[float, float] = (0.0, 0.05),
    blur_sigma_range: tuple[float, float] = (0.0, 1.5),
    brightness_range: tuple[float, float] = (-0.1, 0.1),
    contrast_range: tuple[float, float] = (0.8, 1.2),
) -> np.ndarray:
    sigma = rng.uniform(*blur_sigma_range)
    out = gaussian_filter(image, sigma=sigma) if sigma > 0 else image.copy()
    contrast = rng.uniform(*contrast_range)
    brightness = rng.uniform(*brightness_range)
    out = out * contrast + brightness
    noise_std = rng.uniform(*noise_std_range)
    out = out + rng.normal(scale=noise_std, size=out.shape)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def make_synthetic_pair(
    reference_crop: np.ndarray,
    rng: np.random.Generator,
    max_disp_px: float = 6.0,
    length_scale_px: float = 60.0,
) -> dict[str, np.ndarray]:
    u, v = smooth_random_field(reference_crop.shape, max_disp_px, length_scale_px, rng)
    u, v = inject_shear_band(u, v, rng)
    u, v = inject_crack(u, v, rng)
    i1_raw = warp_image(reference_crop, u, v)
    i0 = augment_image(reference_crop, rng)
    i1 = augment_image(i1_raw, rng)
    strain = displacement_to_strain(u, v)
    return {
        "I0": i0.astype(np.float32),
        "I1": i1.astype(np.float32),
        "u": u.astype(np.float32),
        "v": v.astype(np.float32),
        "exx": strain["exx"].astype(np.float32),
        "eyy": strain["eyy"].astype(np.float32),
        "exy": strain["exy"].astype(np.float32),
    }
