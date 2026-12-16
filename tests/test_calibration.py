import numpy as np
from aidic.calibration import pixel_size_for, to_physical_displacement, SEM_UM_PER_PIXEL

def test_known_sem_file_returns_measured_value():
    assert pixel_size_for("Referenz oben.tif") == SEM_UM_PER_PIXEL
    assert pixel_size_for("Test 1634N oben.tif") == SEM_UM_PER_PIXEL

def test_unknown_file_returns_none():
    assert pixel_size_for("Referenz 2500 oben.bmp") is None

def test_to_physical_displacement_scales_by_pixel_size():
    u = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    v = np.array([[0.0, -1.0], [2.0, -2.0]], dtype=np.float32)
    u_um, v_um = to_physical_displacement(u, v, pixel_size=2.0)
    assert np.allclose(u_um, u * 2.0)
    assert np.allclose(v_um, v * 2.0)
