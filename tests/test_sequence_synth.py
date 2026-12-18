import numpy as np
from aidic.sequence_synth import _fixed_crack_direction, make_synthetic_sequence


def _crop(seed=0, size=96):
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 1.0, size=(size, size)).astype(np.float32)


def test_output_shapes_and_keys():
    rng = np.random.default_rng(0)
    out = make_synthetic_sequence(_crop(), rng, n_frames=10)
    assert set(out.keys()) == {"reference", "current_frames", "fail_frame"}
    assert out["reference"].shape == (96, 96)
    assert len(out["current_frames"]) == 10
    assert all(f.shape == (96, 96) for f in out["current_frames"])
    assert out["fail_frame"] is None or 0 <= out["fail_frame"] < 10


def test_fail_prob_zero_means_no_failure():
    rng = np.random.default_rng(1)
    out = make_synthetic_sequence(_crop(), rng, n_frames=10, fail_prob=0.0)
    assert out["fail_frame"] is None


def test_fail_prob_one_always_schedules_a_failure():
    rng = np.random.default_rng(2)
    out = make_synthetic_sequence(_crop(), rng, n_frames=10, fail_prob=1.0)
    assert out["fail_frame"] is not None


def test_deterministic_given_seeded_rng():
    out_a = make_synthetic_sequence(_crop(), np.random.default_rng(42), n_frames=8)
    out_b = make_synthetic_sequence(_crop(), np.random.default_rng(42), n_frames=8)
    assert out_a["fail_frame"] == out_b["fail_frame"]
    for fa, fb in zip(out_a["current_frames"], out_b["current_frames"]):
        np.testing.assert_array_equal(fa, fb)


def test_frames_after_fail_frame_differ_more_from_reference_than_before_it():
    # crack growth after fail_frame should add a visible discontinuity on top
    # of the smooth ramp, so late-sequence frames deviate more than an equal
    # number of early frames did.
    rng = np.random.default_rng(7)
    out = make_synthetic_sequence(_crop(size=128), rng, n_frames=20, fail_prob=1.0, crack_growth_px=3.0)
    fail = out["fail_frame"]
    assert fail is not None and fail < 19
    ref = out["reference"]
    early_diff = np.abs(out["current_frames"][0].astype(np.float32) - ref).mean()
    late_diff = np.abs(out["current_frames"][-1].astype(np.float32) - ref).mean()
    assert late_diff > early_diff


def test_fixed_crack_direction_with_region_crosses_that_region():
    # Without a region constraint, the crack anchor point is sampled anywhere
    # in the full shape, so for a sizeable fraction of draws the line never
    # crosses the analyzed region at all (region entirely on one side) --
    # found via code review, confirmed by Monte Carlo. A `region` argument
    # should make the line cross that region for all but a negligible,
    # sub-pixel-grazing fraction of draws (the anchor sits strictly inside
    # the region at a continuous coordinate, but the region is sampled on an
    # integer pixel grid, so an extremely rare near-tangent line can still
    # miss every integer sample by a sub-pixel margin).
    shape = (96, 96)
    region = (16, 80, 16, 80)  # matches real usage: pad=16, patch_size=64
    misses = 0
    for seed in range(1000):
        rng = np.random.default_rng(seed)
        dist, _ = _fixed_crack_direction(shape, rng, region=region)
        box = dist[region[0]:region[1], region[2]:region[3]]
        if not (box.min() < 0 < box.max()):
            misses += 1
            assert min(abs(box.min()), abs(box.max())) < 2.0, f"seed {seed}: missed region by more than 2px"
    assert misses / 1000 < 0.01


def test_make_synthetic_sequence_accepts_crack_region_kwarg():
    # Smoke test for the new pass-through: must not raise, and must still
    # return the same shapes as without it.
    rng = np.random.default_rng(3)
    out = make_synthetic_sequence(
        _crop(size=96), rng, n_frames=8, fail_prob=1.0, crack_region=(40, 56, 40, 56)
    )
    assert len(out["current_frames"]) == 8
    assert out["fail_frame"] is not None


def test_precursor_frames_zero_is_byte_identical_to_current_behavior():
    crop = _crop()
    out_a = make_synthetic_sequence(crop, np.random.default_rng(7), n_frames=20, fail_prob=1.0)
    out_b = make_synthetic_sequence(crop, np.random.default_rng(7), n_frames=20, fail_prob=1.0, precursor_frames=0)
    assert out_a["fail_frame"] == out_b["fail_frame"]
    for frame_a, frame_b in zip(out_a["current_frames"], out_b["current_frames"]):
        np.testing.assert_array_equal(frame_a, frame_b)


def test_precursor_frames_produces_nonzero_displacement_before_fail_frame():
    # precursor_frames doesn't consume any rng draws (it's only used in the
    # per-frame jump_px formula), so the same seed with and without it gives
    # the same fail_frame and the same crack direction/noise -- the only
    # difference is the jump_px schedule itself. That isolates the precursor
    # effect instead of comparing against a fail_prob=0.0 run, whose rng
    # stream diverges after the extra fail_frame draw.
    crop = _crop()
    seq_with_precursor = make_synthetic_sequence(
        crop, np.random.default_rng(3), n_frames=20, fail_prob=1.0, fail_horizon_frac=(0.6, 0.6), precursor_frames=5,
    )
    seq_without_precursor = make_synthetic_sequence(
        crop, np.random.default_rng(3), n_frames=20, fail_prob=1.0, fail_horizon_frac=(0.6, 0.6), precursor_frames=0,
    )
    fail_frame = seq_with_precursor["fail_frame"]
    assert fail_frame == seq_without_precursor["fail_frame"]

    before_window = fail_frame - 5 - 1
    np.testing.assert_array_equal(
        seq_with_precursor["current_frames"][before_window],
        seq_without_precursor["current_frames"][before_window],
    )
    assert not np.array_equal(
        seq_with_precursor["current_frames"][fail_frame - 1],
        seq_without_precursor["current_frames"][fail_frame - 1],
    )
