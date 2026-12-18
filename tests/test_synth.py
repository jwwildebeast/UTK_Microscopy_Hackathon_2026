import numpy as np
from aidic.synth import smooth_random_field, warp_image, inject_crack, make_synthetic_pair

def test_smooth_random_field_within_bounds():
    rng = np.random.default_rng(0)
    u, v = smooth_random_field((64, 64), max_disp_px=4.0, length_scale_px=20.0, rng=rng)
    assert np.all(np.abs(u) <= 4.0 + 1e-6)
    assert np.all(np.abs(v) <= 4.0 + 1e-6)

def test_warp_image_zero_displacement_is_identity():
    img = np.random.default_rng(1).random((32, 32)).astype(np.float32)
    z = np.zeros((32, 32), dtype=np.float32)
    out = warp_image(img, z, z)
    assert np.allclose(out, img, atol=1e-5)

def test_warp_image_near_border_no_nan():
    img = np.random.default_rng(2).random((32, 32)).astype(np.float32)
    u = np.full((32, 32), 10.0, dtype=np.float32)
    v = np.full((32, 32), -10.0, dtype=np.float32)
    out = warp_image(img, u, v)
    assert np.isfinite(out).all()

def test_inject_crack_creates_discontinuity():
    rng = np.random.default_rng(3)
    u = np.zeros((40, 40), dtype=np.float32)
    v = np.zeros((40, 40), dtype=np.float32)
    u2, v2 = inject_crack(u, v, rng, crack_prob=1.0, jump_px=2.0)
    assert (np.abs(np.diff(u2, axis=1)) > 0.5).any() or (np.abs(np.diff(v2, axis=1)) > 0.5).any()

def test_make_synthetic_pair_shapes():
    crop = np.random.default_rng(4).random((128, 128)).astype(np.float32)
    rng = np.random.default_rng(5)
    sample = make_synthetic_pair(crop, rng)
    for key in ("I0", "I1", "u", "v"):
        assert sample[key].shape == (128, 128)
        assert sample[key].dtype == np.float32

def test_make_synthetic_pair_includes_strain_keys_matching_displacement_to_strain():
    from aidic.strain import displacement_to_strain
    crop = np.random.default_rng(4).random((128, 128)).astype(np.float32)
    rng = np.random.default_rng(5)
    sample = make_synthetic_pair(crop, rng)
    expected = displacement_to_strain(sample["u"], sample["v"])
    for key in ("exx", "eyy", "exy"):
        assert sample[key].shape == (128, 128)
        assert sample[key].dtype == np.float32
        assert np.allclose(sample[key], expected[key])
