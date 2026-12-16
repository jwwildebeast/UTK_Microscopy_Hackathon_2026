import numpy as np
from scipy.ndimage import gaussian_filter


def displacement_to_strain(
    u: np.ndarray, v: np.ndarray, pixel_size: float = 1.0, smoothing_px: float = 0.0
) -> dict[str, np.ndarray]:
    # smoothing_px > 0 low-pass filters u and v with a Gaussian of that
    # standard deviation (in pixels) before differentiating -- the role of the
    # "strain window" in classical DIC. Raw per-pixel finite differences
    # amplify any pixel-level displacement noise (e.g. a CNN's) into huge,
    # meaningless strain; a linear (uniform-strain) field is unchanged by the
    # filter, so real strain survives while noise is averaged out. Larger
    # values trade spatial resolution of strain gradients for lower noise.
    # The returned displacement fields elsewhere are never smoothed by this.
    # u, v and the (x, y) grid they vary over are both expressed in pixels,
    # so du/dx is already a dimensionless strain. A physical pixel_size
    # (um/px) converts a *displacement* to physical units, but strain is
    # scale-invariant under consistent units and must not be rescaled by it;
    # the parameter is accepted (and unused) only so callers that pass a
    # calibration value for display purposes don't need special-casing.
    del pixel_size
    if smoothing_px < 0:
        raise ValueError(f"smoothing_px must be >= 0, got {smoothing_px}")
    if smoothing_px > 0:
        u = gaussian_filter(np.asarray(u, dtype=np.float64), smoothing_px, mode="nearest")
        v = gaussian_filter(np.asarray(v, dtype=np.float64), smoothing_px, mode="nearest")
    du_dy, du_dx = np.gradient(u)
    dv_dy, dv_dx = np.gradient(v)
    exy = 0.5 * (du_dy + dv_dx)
    return {"exx": du_dx, "eyy": dv_dy, "exy": exy}


def principal_strains(exx: np.ndarray, eyy: np.ndarray, exy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = (exx + eyy) / 2.0
    radius = np.sqrt(((exx - eyy) / 2.0) ** 2 + exy ** 2)
    e1 = mean + radius
    e2 = mean - radius
    return e1, e2


def von_mises_strain(exx: np.ndarray, eyy: np.ndarray, exy: np.ndarray) -> np.ndarray:
    e1, e2 = principal_strains(exx, eyy, exy)
    e3 = -(e1 + e2)
    return np.sqrt((2.0 / 9.0) * ((e1 - e2) ** 2 + (e2 - e3) ** 2 + (e3 - e1) ** 2))


def to_microstrain(strain: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    # Pure unit conversion (1 = 1e6 microstrain / um/m), independent of any
    # pixel-size calibration: strain is already dimensionless (see
    # displacement_to_strain), so this never touches pixel_size.
    return {key: value * 1.0e6 for key, value in strain.items()}
