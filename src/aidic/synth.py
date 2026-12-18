from dataclasses import asdict, dataclass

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


def _random_line(shape: tuple[int, int], rng: np.random.Generator) -> tuple[float, float, float, float]:
    """A random straight line (point cx, cy and unit direction dx, dy) through the field."""
    h, w = shape
    cx, cy = rng.uniform(0, w), rng.uniform(0, h)
    dx, dy = rng.normal(size=2)
    norm = np.hypot(dx, dy)
    if norm < 1e-12:
        dx, dy = 1.0, 0.0
    else:
        dx, dy = dx / norm, dy / norm
    return float(cx), float(cy), float(dx), float(dy)


def _line_distance(xx, yy, line) -> np.ndarray:
    cx, cy, dx, dy = line
    return (xx - cx) * dy - (yy - cy) * dx


def _random_line_distance(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return _line_distance(xx, yy, _random_line(shape, rng))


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


def inject_opening_crack(
    u: np.ndarray,
    v: np.ndarray,
    rng: np.random.Generator,
    opening_range_px: tuple[float, float],
    max_slide_px: float,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]:
    """A straight crack whose faces separate (never interpenetrate), plus some sliding.

    The material on one side of a random line moves by `opening` px away from
    the line and by up to +/- max_slide_px along it. Returns the line so the
    caller can find the opened gap.
    """
    line = _random_line(u.shape, rng)
    _, _, dx, dy = line
    opening = rng.uniform(*opening_range_px)
    slide = rng.uniform(-max_slide_px, max_slide_px)
    nx, ny = dy, -dx  # direction in which the signed line distance increases
    h, w = u.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    moving = (_line_distance(xx, yy, line) > 0).astype(np.float32)
    ju, jv = opening * nx + slide * dx, opening * ny + slide * dy
    return (u + ju * moving).astype(np.float32), (v + jv * moving).astype(np.float32), line


def crack_gap_mask(u: np.ndarray, v: np.ndarray, line) -> np.ndarray:
    """Pixels of the deformed image that lie inside an opened crack.

    warp_image samples each current pixel p from p - d(p); when that source
    is on the other side of the crack, p is in the gap the faces opened up --
    there is no material there, and its displacement is undefined.
    """
    h, w = u.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    here = _line_distance(xx, yy, line) > 0
    source = _line_distance(xx - u, yy - v, line) > 0
    return here != source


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
    crack_gap: bool = False                # v6: opening-only cracks rendered as a visible dark gap
    crack_slide_px: float = 0.0            # v6: max sliding along the crack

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

    @classmethod
    def v6(cls) -> "SynthConfig":
        """v5 + cracks that open (faces separate) and show as a dark gap in the
        current image, as a camera sees a real opened crack. Displacement
        inside the gap is undefined; samples carry a `valid` mask for it."""
        cfg = cls.v5()
        return cls(**{**cfg.to_dict(), "name": "v6", "crack_jump_range_px": (1.0, 10.0),
                      "crack_gap": True, "crack_slide_px": 3.0})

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
    crack_line = None
    if cfg.crack_jump_range_px is None:
        u, v = inject_crack(u, v, rng, crack_prob=cfg.crack_prob, jump_px=cfg.crack_jump_px)
    elif rng.random() < cfg.crack_prob:
        if cfg.crack_gap:
            u, v, crack_line = inject_opening_crack(u, v, rng, cfg.crack_jump_range_px, cfg.crack_slide_px)
        else:
            jump = rng.uniform(*cfg.crack_jump_range_px)
            u, v = inject_crack(u, v, rng, crack_prob=1.0, jump_px=jump)
    if cfg.clip_total:
        u = np.clip(u, -max_disp_px, max_disp_px)
        v = np.clip(v, -max_disp_px, max_disp_px)
    i1_raw = warp_image(reference_crop, u, v)
    valid = np.ones(u.shape, dtype=np.float32)
    if crack_line is not None:
        gap = crack_gap_mask(u, v, crack_line)
        i1_raw[gap] = rng.uniform(0.0, 0.12)  # no material in the opened gap: the camera sees dark
        valid[gap] = 0.0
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
        "valid": valid,
    }
