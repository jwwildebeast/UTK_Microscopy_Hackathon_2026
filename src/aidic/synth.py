from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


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


@dataclass(frozen=True)
class SynthConfig:
    """How synthetic displacement fields are generated.

    The defaults reproduce the v4 generator exactly (same random draws, same
    output), so the shipped checkpoint's training data can be regenerated.
    SynthConfig.v5() adds what real loaded-specimen image pairs look like but
    v4 never produced: rigid shifts, uniform stretch/shear/rotation, a random
    overall load level (small *and* large motion), and more frequent, varied
    cracks.
    """

    name: str = "v4"
    band_prob: float = 0.3
    band_magnitude_px: float = 3.0
    crack_prob: float = 0.15
    crack_jump_px: float = 2.0
    crack_jump_range_px: tuple[float, float] | None = None  # v5: jump drawn uniformly from this range
    affine_prob: float = 0.0
    max_shift_fraction: float = 0.0        # rigid shift per axis, as a fraction of max_disp_px
    max_normal_strain: float = 0.0         # uniform exx / eyy
    max_shear_strain: float = 0.0          # uniform exy
    max_rotation_rad: float = 0.0
    random_load_scale: bool = False        # scale the continuous field by U(0, 1)
    clip_total: bool = False               # clip the final field to +/- max_disp_px

    @classmethod
    def v5(cls) -> "SynthConfig":
        return cls(
            name="v5",
            crack_prob=0.35,
            crack_jump_range_px=(1.0, 6.0),
            affine_prob=0.8,
            max_shift_fraction=0.5,
            max_normal_strain=0.02,
            max_shear_strain=0.01,
            max_rotation_rad=0.01,
            random_load_scale=True,
            clip_total=True,
        )

    def to_dict(self) -> dict:
        return asdict(self)


def inject_affine(
    u: np.ndarray,
    v: np.ndarray,
    rng: np.random.Generator,
    prob: float,
    max_shift_px: float,
    max_normal_strain: float,
    max_shear_strain: float,
    max_rotation_rad: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Add a rigid shift plus a uniform (homogeneous) strain and small rotation.

    The shift is the displacement at the patch center; the strain part grows
    linearly away from it, as in a uniformly loaded specimen.
    """
    if prob <= 0.0 or rng.random() >= prob:
        return u, v
    h, w = u.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x = xx - (w - 1) / 2.0
    y = yy - (h - 1) / 2.0
    tx, ty = rng.uniform(-max_shift_px, max_shift_px, size=2)
    exx, eyy = rng.uniform(-max_normal_strain, max_normal_strain, size=2)
    exy = rng.uniform(-max_shear_strain, max_shear_strain)
    rot = rng.uniform(-max_rotation_rad, max_rotation_rad)
    # displacement gradient = symmetric strain + antisymmetric rotation
    u2 = u + tx + exx * x + (exy - rot) * y
    v2 = v + ty + (exy + rot) * x + eyy * y
    return u2.astype(np.float32), v2.astype(np.float32)


def make_synthetic_pair(
    reference_crop: np.ndarray,
    rng: np.random.Generator,
    max_disp_px: float = 6.0,
    length_scale_px: float = 60.0,
    config: SynthConfig | None = None,
) -> dict[str, np.ndarray]:
    cfg = config if config is not None else SynthConfig()
    u, v = smooth_random_field(reference_crop.shape, max_disp_px, length_scale_px, rng)
    u, v = inject_shear_band(u, v, rng, band_prob=cfg.band_prob, magnitude_px=cfg.band_magnitude_px)
    u, v = inject_affine(
        u, v, rng,
        prob=cfg.affine_prob,
        max_shift_px=cfg.max_shift_fraction * max_disp_px,
        max_normal_strain=cfg.max_normal_strain,
        max_shear_strain=cfg.max_shear_strain,
        max_rotation_rad=cfg.max_rotation_rad,
    )
    if cfg.random_load_scale:
        scale = rng.uniform(0.0, 1.0)
        u, v = (u * scale).astype(np.float32), (v * scale).astype(np.float32)
    if cfg.crack_jump_range_px is None:
        u, v = inject_crack(u, v, rng, crack_prob=cfg.crack_prob, jump_px=cfg.crack_jump_px)
    elif rng.random() < cfg.crack_prob:
        jump = rng.uniform(*cfg.crack_jump_range_px)
        u, v = inject_crack(u, v, rng, crack_prob=1.0, jump_px=jump)
    if cfg.clip_total:
        u = np.clip(u, -max_disp_px, max_disp_px)
        v = np.clip(v, -max_disp_px, max_disp_px)
    i1_raw = warp_image(reference_crop, u, v)
    i0 = augment_image(reference_crop, rng)
    i1 = augment_image(i1_raw, rng)
    return {
        "I0": i0.astype(np.float32),
        "I1": i1.astype(np.float32),
        "u": u.astype(np.float32),
        "v": v.astype(np.float32),
    }
