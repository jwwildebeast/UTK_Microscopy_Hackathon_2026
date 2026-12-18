import numpy as np
import torch
from aidic.model import DisplacementNet
from aidic.sequence_dataset import SyntheticFaultDataset

REFS = ["AI_DIC/Referenz 2500 oben.bmp", "AI_DIC/Referenz oben.tif"]


def _tiny_displacement_model():
    return DisplacementNet(base_channels=4, max_disp_px=5.0)


def test_dataset_length():
    ds = SyntheticFaultDataset(REFS, _tiny_displacement_model(), patch_size=64, length=4, n_frames=6)
    assert len(ds) == 4


def test_item_shapes_and_dtypes():
    ds = SyntheticFaultDataset(REFS, _tiny_displacement_model(), patch_size=64, length=4, n_frames=6)
    item = ds[0]
    assert item["features"].shape == (6, 20)
    assert item["labels"].shape == (6,)
    assert item["features"].dtype == torch.float32
    assert item["labels"].dtype == torch.float32
    assert set(torch.unique(item["labels"]).tolist()) <= {0.0, 1.0}


def test_dataset_is_deterministic_given_seed():
    # Shares one model instance: a freshly-constructed DisplacementNet has
    # randomly-initialized weights, which would make ds_a and ds_b's CNN
    # predictions differ regardless of the dataset's own seeded RNG. This
    # test isolates the dataset's determinism, not the model's.
    model = _tiny_displacement_model()
    ds_a = SyntheticFaultDataset(REFS, model, patch_size=64, length=4, n_frames=6, seed=42)
    ds_b = SyntheticFaultDataset(REFS, model, patch_size=64, length=4, n_frames=6, seed=42)
    torch.testing.assert_close(ds_a[2]["features"], ds_b[2]["features"])
    torch.testing.assert_close(ds_a[2]["labels"], ds_b[2]["labels"])


def test_no_failure_sequence_has_all_zero_labels(monkeypatch):
    import aidic.sequence_dataset as seq_ds_module
    real = seq_ds_module.make_synthetic_sequence

    def forced_no_failure(*args, **kwargs):
        out = real(*args, **kwargs)
        out["fail_frame"] = None
        return out

    monkeypatch.setattr(seq_ds_module, "make_synthetic_sequence", forced_no_failure)
    ds = SyntheticFaultDataset(REFS, _tiny_displacement_model(), patch_size=64, length=2, n_frames=6, horizon=5)
    assert torch.all(ds[0]["labels"] == 0.0)


def test_dataset_passes_horizon_as_precursor_frames(monkeypatch):
    import aidic.sequence_dataset as seq_ds_module
    real = seq_ds_module.make_synthetic_sequence
    calls = []

    def spy(*args, **kwargs):
        calls.append(kwargs.get("precursor_frames"))
        return real(*args, **kwargs)

    monkeypatch.setattr(seq_ds_module, "make_synthetic_sequence", spy)
    ds = SyntheticFaultDataset(REFS, _tiny_displacement_model(), n_frames=10, horizon=4, patch_size=32, length=1, seed=0)
    ds[0]
    assert calls == [4]


def test_dataset_constrains_crack_to_the_analyzed_patch(monkeypatch):
    # Found via code review: without this, the crack anchor is sampled
    # anywhere in the padded crop, so for a meaningful fraction of "failing"
    # sequences the crack never crosses the center patch that actually gets
    # analyzed, and that sequence's labeled fault has no visible signal.
    import aidic.sequence_dataset as seq_ds_module
    real = seq_ds_module.make_synthetic_sequence
    recorded_regions = []

    def spy(*args, **kwargs):
        recorded_regions.append(kwargs.get("crack_region"))
        return real(*args, **kwargs)

    monkeypatch.setattr(seq_ds_module, "make_synthetic_sequence", spy)
    patch_size = 64
    max_disp_px_end = 8.0
    crack_growth_px = 0.6
    n_frames = 6
    horizon = 5
    ds = SyntheticFaultDataset(
        REFS, _tiny_displacement_model(), patch_size=patch_size, length=1, n_frames=n_frames,
        horizon=horizon, max_disp_px_end=max_disp_px_end, crack_growth_px=crack_growth_px,
    )
    ds[0]
    # Must match SyntheticFaultDataset.__getitem__'s pad formula: covers the
    # displacement ramp plus the worst-case total crack growth (found via
    # code review -- the previous fixed "+8" fudge factor let a large enough
    # crack_growth_px warp in content reflected from beyond the crop,
    # contaminating features with boundary artifacts instead of real signal).
    pad = int(np.ceil(max_disp_px_end)) + int(np.ceil(crack_growth_px * (n_frames + horizon))) + 8
    assert recorded_regions[0] == (pad, pad + patch_size, pad, pad + patch_size)


def test_precursor_signal_is_detectable_in_extracted_features():
    # Found via code review: the precursor-timing fix alone (Task 1/2) did
    # not make failing sequences distinguishable in the 20 extracted
    # features -- at the original 0.6px/frame crack_growth_px, the crack's
    # contribution was smaller than ordinary sequence-to-sequence noise, so
    # a trained ensemble performed no better than always predicting
    # no-fault. Raising crack_growth_px's default (with padding scaled to
    # match, so the larger displacement doesn't warp in boundary-reflected
    # content instead of a genuine discontinuity) must produce a real,
    # measurable drop in classical confidence during the positive-label
    # window versus non-failing sequences. Uses one dataset at fail_prob=0.5
    # and splits post-hoc by outcome (not two same-seeded calls at
    # fail_prob=1.0 vs 0.0 -- those diverge in rng-call-count after the
    # extra `fail_frame` draw, contaminating the comparison with unrelated
    # noise, the same pitfall already found and fixed in test_sequence_synth.py).
    model = _tiny_displacement_model()
    n_frames, horizon, patch_size = 14, 4, 48
    mean_confidence_idx = 8  # see sequence_features.FEATURE_NAMES
    ds = SyntheticFaultDataset(
        REFS, model, n_frames=n_frames, horizon=horizon, patch_size=patch_size,
        length=40, fail_prob=0.5, step=8, subset=16, search=6, seed=0,
    )
    fail_vals, nofail_vals = [], []
    for i in range(len(ds)):
        item = ds[i]
        labels = item["labels"].numpy()
        confidence = item["features"].numpy()[:, mean_confidence_idx]
        if labels.max() > 0:
            fail_vals.append(confidence[labels > 0].mean())
        else:
            nofail_vals.append(confidence[-horizon:].mean())
    assert len(fail_vals) >= 5 and len(nofail_vals) >= 5  # sanity: both groups present
    assert np.mean(fail_vals) < np.mean(nofail_vals)


def test_dataset_pad_grows_with_crack_growth_px(monkeypatch):
    # A larger crack_growth_px means more total displacement can accumulate
    # by the last frame, so the padding must grow to match -- otherwise a
    # large crack_growth_px warps in boundary-reflected content instead of a
    # genuine localized discontinuity (found via code review).
    import aidic.sequence_dataset as seq_ds_module
    real = seq_ds_module.make_synthetic_sequence
    recorded_regions = []

    def spy(*args, **kwargs):
        recorded_regions.append(kwargs.get("crack_region"))
        return real(*args, **kwargs)

    monkeypatch.setattr(seq_ds_module, "make_synthetic_sequence", spy)
    model = _tiny_displacement_model()
    SyntheticFaultDataset(REFS, model, patch_size=64, length=1, n_frames=6, crack_growth_px=0.6)[0]
    SyntheticFaultDataset(REFS, model, patch_size=64, length=1, n_frames=6, crack_growth_px=2.0)[0]
    small_pad = recorded_regions[0][0]
    large_pad = recorded_regions[1][0]
    assert large_pad > small_pad


def test_fail_frame_near_start_does_not_crash_and_saturates_labels(monkeypatch):
    import aidic.sequence_dataset as seq_ds_module
    real = seq_ds_module.make_synthetic_sequence

    def forced_early_failure(*args, **kwargs):
        out = real(*args, **kwargs)
        out["fail_frame"] = 0
        return out

    monkeypatch.setattr(seq_ds_module, "make_synthetic_sequence", forced_early_failure)
    ds = SyntheticFaultDataset(REFS, _tiny_displacement_model(), patch_size=64, length=2, n_frames=6, horizon=5)
    item = ds[0]  # must not raise
    assert torch.all(item["labels"] == 1.0)  # fail_frame=0, horizon=5 covers every frame 0..5
