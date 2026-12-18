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


# ---- SynthConfig: v4 must stay bit-identical; v5 adds shifts/stretches/cracks ----
import hashlib
import pytest
from aidic.synth import SynthConfig, inject_affine

def _digest(sample):
    return hashlib.sha256(b"".join(sample[k].tobytes() for k in ("I0", "I1", "u", "v"))).hexdigest()[:16]

@pytest.mark.parametrize("seed,expected", [(5, "a0de212610c9420a"), (11, "2e76b56daffde901"), (23, "92001b5dae944593")])
def test_default_config_reproduces_v4_generator_exactly(seed, expected):
    # Digests recorded from the generator before SynthConfig existed, so the
    # shipped v4 checkpoint's training data can still be regenerated exactly.
    crop = np.random.default_rng(4).random((128, 128)).astype(np.float32)
    for cfg in (None, SynthConfig()):
        s = make_synthetic_pair(crop, np.random.default_rng(seed), max_disp_px=30.0, length_scale_px=80.0, config=cfg)
        assert _digest(s) == expected

def test_inject_affine_is_a_uniform_shift_plus_uniform_strain():
    rng = np.random.default_rng(0)
    z = np.zeros((101, 101), dtype=np.float32)
    u, v = inject_affine(z, z, rng, prob=1.0, max_shift_px=10.0, max_normal_strain=0.02,
                         max_shear_strain=0.01, max_rotation_rad=0.01)
    du_dy, du_dx = np.gradient(u.astype(np.float64)); dv_dy, dv_dx = np.gradient(v.astype(np.float64))
    for g in (du_dx, du_dy, dv_dx, dv_dy):
        assert np.allclose(g, g[50, 50], atol=1e-5)          # constant gradient = uniform strain
    assert abs(du_dx[0, 0]) <= 0.02 + 1e-6 and abs(dv_dy[0, 0]) <= 0.02 + 1e-6
    assert abs(0.5 * (du_dy[0, 0] + dv_dx[0, 0])) <= 0.01 + 1e-6
    assert abs(u[50, 50]) <= 10.0 + 1e-6 and abs(v[50, 50]) <= 10.0 + 1e-6   # shift = value at the center

def test_inject_affine_probability_zero_is_a_no_op_and_draws_nothing():
    rng = np.random.default_rng(0)
    z = np.ones((8, 8), dtype=np.float32)
    u, v = inject_affine(z, z, rng, prob=0.0, max_shift_px=10.0, max_normal_strain=0.02,
                         max_shear_strain=0.01, max_rotation_rad=0.01)
    assert u is z and v is z
    assert rng.random() == np.random.default_rng(0).random()

def test_v5_total_displacement_never_exceeds_max_disp():
    crop = np.random.default_rng(4).random((160, 160)).astype(np.float32)
    for seed in range(40):
        s = make_synthetic_pair(crop, np.random.default_rng(seed), max_disp_px=12.0, length_scale_px=40.0,
                                config=SynthConfig.v5())
        assert np.abs(s["u"]).max() <= 12.0 + 1e-5 and np.abs(s["v"]).max() <= 12.0 + 1e-5

def test_v5_covers_small_and_large_displacements_shifts_and_cracks():
    crop = np.random.default_rng(4).random((128, 128)).astype(np.float32)
    peaks, mean_shifts, cracked = [], [], 0
    for seed in range(200):
        s = make_synthetic_pair(crop, np.random.default_rng(seed), max_disp_px=30.0, length_scale_px=80.0,
                                config=SynthConfig.v5())
        mag = np.hypot(s["u"], s["v"])
        peaks.append(mag.max())
        mean_shifts.append(np.hypot(s["u"].mean(), s["v"].mean()))
        # a crack is a >= 1 px jump between neighbouring pixels
        jumps = np.maximum(np.abs(np.diff(s["u"], axis=0)).max(), np.abs(np.diff(s["u"], axis=1)).max())
        jumps = max(jumps, np.abs(np.diff(s["v"], axis=0)).max(), np.abs(np.diff(s["v"], axis=1)).max())
        cracked += jumps >= 1.0
    peaks = np.array(peaks)
    assert (peaks < 10).mean() > 0.1          # v4 always peaked at max_disp_px; v5 includes small motion
    assert (peaks > 20).mean() > 0.1          # ...and still large motion
    assert np.mean(np.array(mean_shifts) > 5) > 0.3   # many samples dominated by a rigid shift
    assert 0.2 < cracked / 200 < 0.6          # crack examples are common but not universal


# ---- v6: cracks that open render a visible gap; displacement there is masked ----

@pytest.mark.parametrize("seed,expected", [(5, "ee252dd932bd276d"), (11, "ef155a13288c4418"), (23, "933c36e447c2c48d")])
def test_v5_config_output_is_unchanged(seed, expected):
    crop = np.random.default_rng(4).random((128, 128)).astype(np.float32)
    s = make_synthetic_pair(crop, np.random.default_rng(seed), max_disp_px=30.0, length_scale_px=80.0,
                            config=SynthConfig.v5())
    assert _digest(s) == expected

def test_every_sample_has_a_valid_mask_all_true_without_a_gap():
    crop = np.random.default_rng(4).random((96, 96)).astype(np.float32)
    for cfg in (None, SynthConfig.v5()):
        s = make_synthetic_pair(crop, np.random.default_rng(0), max_disp_px=10.0, length_scale_px=30.0, config=cfg)
        assert s["valid"].shape == (96, 96) and s["valid"].dtype == np.float32
        assert s["valid"].min() == 1.0

def _v6_cracked_samples(n=60, size=160):
    crop = np.full((size, size), 0.7, dtype=np.float32) + 0.2 * np.random.default_rng(4).random((size, size)).astype(np.float32)
    out = []
    for seed in range(n):
        s = make_synthetic_pair(crop, np.random.default_rng(seed), max_disp_px=20.0, length_scale_px=60.0,
                                config=SynthConfig.v6())
        if (s["valid"] == 0).any():
            out.append(s)
    return out

def test_v6_opened_cracks_render_a_dark_gap_marked_invalid():
    samples = _v6_cracked_samples()
    assert 0.15 < len(samples) / 60 < 0.6            # crack_prob 0.35
    for s in samples:
        gap = s["valid"] == 0
        # the gap is dark in the current image, the surrounding material is not
        assert s["I1"][gap].mean() < s["I1"][~gap].mean() - 0.25
        # the gap is a thin strip, not a large region
        assert gap.mean() < 0.2

def test_v6_crack_faces_separate_not_interpenetrate():
    # opening-only: across the crack the displacement jump must point away from the line
    from aidic.synth import inject_opening_crack
    rng = np.random.default_rng(0)
    for _ in range(20):
        z = np.zeros((120, 120), dtype=np.float32)
        u, v, (cx, cy, dx, dy) = inject_opening_crack(z, z, rng, opening_range_px=(2.0, 6.0), max_slide_px=3.0)
        nx, ny = dy, -dx                                    # direction in which the line distance increases
        jump_u = u[(np.mgrid[0:120, 0:120][1] - cx) * dy - (np.mgrid[0:120, 0:120][0] - cy) * dx > 0].mean()
        jump_v = v[(np.mgrid[0:120, 0:120][1] - cx) * dy - (np.mgrid[0:120, 0:120][0] - cy) * dx > 0].mean()
        opening = jump_u * nx + jump_v * ny
        assert 2.0 - 1e-5 <= opening <= 6.0 + 1e-5

def test_v6_total_displacement_never_exceeds_max_disp():
    crop = np.random.default_rng(4).random((160, 160)).astype(np.float32)
    for seed in range(40):
        s = make_synthetic_pair(crop, np.random.default_rng(seed), max_disp_px=12.0, length_scale_px=40.0,
                                config=SynthConfig.v6())
        assert np.abs(s["u"]).max() <= 12.0 + 1e-5 and np.abs(s["v"]).max() <= 12.0 + 1e-5
