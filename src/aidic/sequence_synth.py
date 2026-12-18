import numpy as np

from aidic.synth import augment_image, smooth_random_field, warp_image


def _fixed_crack_direction(
    shape: tuple[int, int],
    rng: np.random.Generator,
    region: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, float]:
    # Same small line-distance formula as synth._random_line_distance,
    # reimplemented locally: inject_crack re-randomizes this line on every
    # call, which would make the crack jump to a new location each frame
    # instead of growing in place.
    #
    # The anchor point (cx, cy) is sampled from `region` (top, bottom, left,
    # right) when given, instead of the whole `shape`: the anchor point sits
    # exactly on the line (distance 0), so anchoring it inside the region
    # that will actually be analyzed guarantees the line crosses that region
    # -- without a region constraint, a sizeable fraction of draws place the
    # whole region entirely on one side of the line, where the "crack"
    # degenerates into a uniform shift with no local discontinuity at all.
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if region is None:
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
    else:
        top, bottom, left, right = region
        cx, cy = rng.uniform(left, right), rng.uniform(top, bottom)
    dx, dy = rng.normal(size=2)
    norm = np.hypot(dx, dy)
    if norm < 1e-12:
        dx, dy = 1.0, 0.0
    else:
        dx, dy = dx / norm, dy / norm
    dist = (xx - cx) * dy - (yy - cy) * dx
    angle = rng.uniform(0, 2 * np.pi)
    return dist, angle


def make_synthetic_sequence(
    reference_crop: np.ndarray,
    rng: np.random.Generator,
    n_frames: int = 30,
    max_disp_px_start: float = 2.0,
    max_disp_px_end: float = 8.0,
    length_scale_px: float = 60.0,
    fail_prob: float = 0.5,
    fail_horizon_frac: tuple[float, float] = (0.5, 0.9),
    crack_growth_px: float = 0.6,
    crack_region: tuple[int, int, int, int] | None = None,
    precursor_frames: int = 0,
) -> dict:
    u_dir, v_dir = smooth_random_field(reference_crop.shape, 1.0, length_scale_px, rng)

    fails = rng.random() < fail_prob
    fail_frame = int(round(rng.uniform(*fail_horizon_frac) * n_frames)) if fails else None

    crack_dist, crack_angle = _fixed_crack_direction(reference_crop.shape, rng, region=crack_region)
    crack_step = (crack_dist > 0).astype(np.float32)

    reference = augment_image(reference_crop, rng)
    current_frames = []
    for i in range(n_frames):
        progress = (i + 1) / n_frames
        max_disp = max_disp_px_start + (max_disp_px_end - max_disp_px_start) * progress
        u = u_dir * max_disp
        v = v_dir * max_disp

        k = i - fail_frame if fail_frame is not None else None
        if k is not None and k >= -precursor_frames:
            jump_px = crack_growth_px * (k + precursor_frames + 1)
            u = u + jump_px * crack_step * np.cos(crack_angle)
            v = v + jump_px * crack_step * np.sin(crack_angle)

        warped = warp_image(reference_crop, u, v)
        current_frames.append(augment_image(warped, rng))

    return {
        "reference": reference,
        "current_frames": current_frames,
        "fail_frame": fail_frame,
    }
