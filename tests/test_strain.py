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

def test_smoothing_preserves_uniform_strain():
    # A linear displacement field is unchanged by Gaussian smoothing (away
    # from the borders), so the measured strain must not change either.
    y, x = np.mgrid[0:120, 0:120].astype(np.float32)
    u, v = 0.01 * x, -0.005 * y + 0.002 * x
    raw = displacement_to_strain(u, v)
    smooth = displacement_to_strain(u, v, smoothing_px=8.0)
    core = (slice(30, -30), slice(30, -30))
    for k in ("exx", "eyy", "exy"):
        assert np.allclose(smooth[k][core], raw[k][core], atol=1e-4)

def test_smoothing_suppresses_pixel_noise():
    rng = np.random.default_rng(0)
    # Large field: after smoothing, the noise is correlated over ~2*16 px, so
    # the core needs many such cells for its median to estimate the strain.
    y, x = np.mgrid[0:600, 0:600].astype(np.float32)
    u = 0.005 * x + rng.normal(scale=2.0, size=x.shape)   # 0.5 % strain + 2 px noise
    v = rng.normal(scale=2.0, size=x.shape)
    raw = displacement_to_strain(u, v)
    smooth = displacement_to_strain(u, v, smoothing_px=16.0)
    core = (slice(60, -60), slice(60, -60))
    assert raw["exx"][core].std() > 1.0                     # raw: noise ~ 100 % strain
    assert smooth["exx"][core].std() < raw["exx"][core].std() / 100   # >100x less noise
    assert abs(np.median(smooth["exx"][core]) - 0.005) < 5e-4

def test_zero_smoothing_is_the_default_behavior():
    rng = np.random.default_rng(1)
    u, v = rng.normal(size=(40, 40)), rng.normal(size=(40, 40))
    a, b = displacement_to_strain(u, v), displacement_to_strain(u, v, smoothing_px=0.0)
    for k in ("exx", "eyy", "exy"):
        assert np.array_equal(a[k], b[k])
