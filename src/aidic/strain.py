import numpy as np


def displacement_to_strain(u: np.ndarray, v: np.ndarray, pixel_size: float = 1.0) -> dict[str, np.ndarray]:
    du_dy, du_dx = np.gradient(u)
    dv_dy, dv_dx = np.gradient(v)
    exx = du_dx / pixel_size
    eyy = dv_dy / pixel_size
    exy = 0.5 * (du_dy + dv_dx) / pixel_size
    return {"exx": exx, "eyy": eyy, "exy": exy}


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
