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

def test_train_default_device_is_auto_detected(monkeypatch, tmp_path):
    # train() must not hard-code a platform-specific device (it used to
    # default to Apple's "mps", which fails on Linux/Windows).
    import aidic.train as train_mod
    monkeypatch.setattr(train_mod, "default_device", lambda: "cpu")
    ckpt = tmp_path / "model.pt"
    train(reference_paths=REFS, epochs=1, batch_size=4, patch_size=64,
          dataset_length=4, checkpoint_path=str(ckpt))
    assert ckpt.exists()

def test_train_with_worker_processes_matches_single_process(tmp_path):
    # Samples are seeded by index, so parallel data loading must not change
    # what the model is trained on.
    kwargs = dict(reference_paths=REFS, epochs=1, batch_size=4, patch_size=64,
                  dataset_length=8, device="cpu", shuffle=False)
    torch.manual_seed(0)
    h0 = train(checkpoint_path=str(tmp_path / "a.pt"), num_workers=0, **kwargs)
    torch.manual_seed(0)
    h2 = train(checkpoint_path=str(tmp_path / "b.pt"), num_workers=2, **kwargs)
    assert abs(h0["loss"][0] - h2["loss"][0]) < 1e-5

def test_train_forwards_synth_config_to_dataset(monkeypatch, tmp_path):
    from aidic.synth import SynthConfig
    import aidic.train as train_mod
    captured = {}
    orig = train_mod.SyntheticDICDataset

    class Spy(orig):
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(train_mod, "SyntheticDICDataset", Spy)
    cfg = SynthConfig.v5()
    train(reference_paths=REFS, epochs=1, batch_size=4, patch_size=64, dataset_length=4, device="cpu",
          checkpoint_path=str(tmp_path / "m.pt"), max_disp_px=20.0, synth_config=cfg)
    assert captured["synth_config"] is cfg
    saved = torch.load(tmp_path / "m.pt", map_location="cpu")
    assert saved["synth_config"]["name"] == "v5"     # recorded in the checkpoint for provenance
