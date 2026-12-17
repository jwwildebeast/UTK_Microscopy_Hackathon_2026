import numpy as np
from aidic.sequence_synth import make_synthetic_sequence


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
