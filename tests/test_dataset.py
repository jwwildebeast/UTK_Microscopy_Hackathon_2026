import torch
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

def test_dataset_is_deterministic_given_seed():
    ds_a = SyntheticDICDataset(REFS, patch_size=64, length=10, seed=42)
    ds_b = SyntheticDICDataset(REFS, patch_size=64, length=10, seed=42)
    for key in ("I0", "I1", "u", "v"):
        assert torch.allclose(ds_a[3][key], ds_b[3][key])

def test_dataset_all_indices_are_valid():
    ds = SyntheticDICDataset(REFS, patch_size=64, length=20, seed=1)
    for i in range(len(ds)):
        ds[i]  # must not raise for any reference image / crop location it picks
