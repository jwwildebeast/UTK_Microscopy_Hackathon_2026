import numpy as np
from aidic.strain import displacement_to_strain, principal_strains, von_mises_strain

def test_uniform_stretch():
    y, x = np.mgrid[0:50, 0:50].astype(np.float32)
    u, v = 0.01 * x, np.zeros_like(x)
    s = displacement_to_strain(u, v)
    core = (slice(5, -5), slice(5, -5))
    assert np.allclose(s["exx"][core], 0.01, atol=1e-3)
    assert np.allclose(s["eyy"][core], 0.0, atol=1e-3)
    assert np.allclose(s["exy"][core], 0.0, atol=1e-3)

def test_simple_shear():
    y, x = np.mgrid[0:50, 0:50].astype(np.float32)
    u, v = 0.02 * y, np.zeros_like(y)
    s = displacement_to_strain(u, v)
    core = (slice(5, -5), slice(5, -5))
    assert np.allclose(s["exy"][core], 0.01, atol=1e-3)

def test_von_mises_zero_for_zero_strain():
    z = np.zeros((10, 10), dtype=np.float32)
    assert np.allclose(von_mises_strain(z, z, z), 0.0)

def test_principal_strains_descending_order():
    exx = np.array([[0.02]]); eyy = np.array([[-0.01]]); exy = np.array([[0.0]])
    e1, e2 = principal_strains(exx, eyy, exy)
    assert e1[0, 0] >= e2[0, 0]
