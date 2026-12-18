import numpy as np
import torch
import aidic.dataset as dataset_module
from aidic.dataset import SyntheticDICDataset

REFS = ["AI_DIC/Referenz 2500 oben.bmp", "AI_DIC/Referenz oben.tif"]

def test_dataset_length():
    ds = SyntheticDICDataset(REFS, patch_size=64, length=10)
    assert len(ds) == 10

def test_dataset_item_shapes_and_dtypes():
    ds = SyntheticDICDataset(REFS, patch_size=64, length=10)
    item = ds[0]
    assert item["I0"].shape == (1, 64, 64)
    assert item["I1"].shape == (1, 64, 64)
    assert item["u"].shape == (64, 64)
    assert item["v"].shape == (64, 64)
    for key in item:
        assert item[key].dtype == torch.float32

def test_dataset_item_includes_strain_tensor_with_correct_shape_and_dtype():
    ds = SyntheticDICDataset(REFS, patch_size=64, length=10)
    item = ds[0]
    assert item["strain"].shape == (3, 64, 64)
    assert item["strain"].dtype == torch.float32

def test_dataset_strain_is_deterministic_given_seed():
    ds_a = SyntheticDICDataset(REFS, patch_size=64, length=10, seed=42)
    ds_b = SyntheticDICDataset(REFS, patch_size=64, length=10, seed=42)
    assert torch.allclose(ds_a[3]["strain"], ds_b[3]["strain"])

def test_dataset_is_deterministic_given_seed():
    ds_a = SyntheticDICDataset(REFS, patch_size=64, length=10, seed=42)
    ds_b = SyntheticDICDataset(REFS, patch_size=64, length=10, seed=42)
    for key in ("I0", "I1", "u", "v"):
        assert torch.allclose(ds_a[3][key], ds_b[3][key])

def test_dataset_all_indices_are_valid():
    ds = SyntheticDICDataset(REFS, patch_size=64, length=20, seed=1)
    for i in range(len(ds)):
        ds[i]  # must not raise for any reference image / crop location it picks

def test_dataset_pads_crop_before_warping_to_avoid_border_reflection_artifacts(monkeypatch):
    patch_size = 64
    max_disp_px = 20.0
    recorded_shapes = []
    real_make_synthetic_pair = dataset_module.make_synthetic_pair

    def spy(reference_crop, rng, **kwargs):
        recorded_shapes.append(reference_crop.shape)
        return real_make_synthetic_pair(reference_crop, rng, **kwargs)

    monkeypatch.setattr(dataset_module, "make_synthetic_pair", spy)

    ds = SyntheticDICDataset(REFS, patch_size=patch_size, length=5, max_disp_px=max_disp_px, seed=7)
    item = ds[0]

    expected_pad = int(np.ceil(max_disp_px)) + 8
    expected_padded_size = patch_size + 2 * expected_pad
    assert recorded_shapes[0] == (expected_padded_size, expected_padded_size)
    assert item["I0"].shape == (1, patch_size, patch_size)
    assert item["I1"].shape == (1, patch_size, patch_size)
    assert item["u"].shape == (patch_size, patch_size)
    assert item["v"].shape == (patch_size, patch_size)
