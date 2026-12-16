import numpy as np
from aidic.strain import displacement_to_strain, principal_strains, von_mises_strain, to_microstrain

def test_uniform_stretch():
    y, x = np.mgrid[0:50, 0:50].astype(np.float32)
    u, v = 0.01 * x, np.zeros_like(x)
    s = displacement_to_strain(u, v)
    core = (slice(5, -5), slice(5, -5))
    assert np.allclose(s["exx"][core], 0.01, atol=1e-3)
    assert np.allclose(s["eyy"][core], 0.0, atol=1e-3)
    assert np.allclose(s["exy"][core], 0.0, atol=1e-3)

def test_strain_is_scale_invariant_to_pixel_size():
    # u, v are already in pixel units, and the gradient step is implicitly
    # 1 pixel, so du/dx is already a dimensionless strain. A physical
    # calibration factor (um/px) must not rescale it: strain is the same
    # whether or not the image happens to be calibrated to physical units.
    y, x = np.mgrid[0:50, 0:50].astype(np.float32)
    u, v = 0.01 * x, np.zeros_like(x)
    s_uncalibrated = displacement_to_strain(u, v)
    s_calibrated = displacement_to_strain(u, v, pixel_size=10.0 / 270.0)
    core = (slice(5, -5), slice(5, -5))
    assert np.allclose(s_calibrated["exx"][core], s_uncalibrated["exx"][core])
    assert np.allclose(s_calibrated["eyy"][core], s_uncalibrated["eyy"][core])
    assert np.allclose(s_calibrated["exy"][core], s_uncalibrated["exy"][core])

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

def test_to_microstrain_scales_by_one_million():
    strain = {"exx": np.array([[0.001]]), "eyy": np.array([[-0.0005]]), "exy": np.array([[0.0]])}
    microstrain = to_microstrain(strain)
    assert np.allclose(microstrain["exx"], 1000.0)
    assert np.allclose(microstrain["eyy"], -500.0)
    assert np.allclose(microstrain["exy"], 0.0)
