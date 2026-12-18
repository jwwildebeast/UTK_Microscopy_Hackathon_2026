import os
import torch
from aidic.train import train

REFS = ["AI_DIC/Referenz 2500 oben.bmp", "AI_DIC/Referenz oben.tif"]

def test_train_smoke_runs_and_loss_decreases(tmp_path):
    ckpt = tmp_path / "model.pt"
    history = train(
        reference_paths=REFS, epochs=2, batch_size=4, patch_size=64,
        dataset_length=16, device="cpu", checkpoint_path=str(ckpt),
    )
    assert history["loss"][-1] < history["loss"][0]
    assert ckpt.exists()
    saved = torch.load(ckpt, map_location="cpu")
    assert saved["max_disp_px"] == 6.0
    assert "model_state_dict" in saved

def test_train_predict_strain_smoke_runs_and_loss_decreases(tmp_path):
    ckpt = tmp_path / "model.pt"
    history = train(
        reference_paths=REFS, epochs=2, batch_size=4, patch_size=64,
        dataset_length=16, device="cpu", checkpoint_path=str(ckpt),
        predict_strain=True,
    )
    assert history["loss"][-1] < history["loss"][0]
    saved = torch.load(ckpt, map_location="cpu")
    assert saved["predict_strain"] is True

def test_train_default_checkpoint_has_predict_strain_false(tmp_path):
    ckpt = tmp_path / "model.pt"
    train(
        reference_paths=REFS, epochs=1, batch_size=4, patch_size=64,
        dataset_length=8, device="cpu", checkpoint_path=str(ckpt),
    )
    saved = torch.load(ckpt, map_location="cpu")
    assert saved["predict_strain"] is False

def test_train_forwards_displacement_params_to_dataset(monkeypatch, tmp_path):
    captured = {}
    import aidic.train as train_mod
    orig_dataset = train_mod.SyntheticDICDataset

    class SpyDataset(orig_dataset):
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(train_mod, "SyntheticDICDataset", SpyDataset)
    ckpt = tmp_path / "model.pt"
    train(
        reference_paths=REFS, epochs=1, batch_size=4, patch_size=64,
        dataset_length=8, device="cpu", checkpoint_path=str(ckpt),
        max_disp_px=40.0, length_scale_px=100.0,
    )
    assert captured["max_disp_px"] == 40.0
    assert captured["length_scale_px"] == 100.0
