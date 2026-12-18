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
    ds = SyntheticFaultDataset(
        REFS, _tiny_displacement_model(), patch_size=patch_size, length=1, n_frames=6,
        max_disp_px_end=max_disp_px_end,
    )
    ds[0]
    pad = int(np.ceil(max_disp_px_end)) + 8
    assert recorded_regions[0] == (pad, pad + patch_size, pad, pad + patch_size)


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
