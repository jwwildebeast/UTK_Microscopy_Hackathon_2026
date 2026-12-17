import torch
from aidic.model import DisplacementNet
from aidic.train_fault_lstm import train_fault_lstm

REFS = ["AI_DIC/Referenz 2500 oben.bmp", "AI_DIC/Referenz oben.tif"]


def test_train_smoke_runs_and_loss_is_finite_and_decreases(tmp_path):
    ckpt = tmp_path / "fault_lstm.pt"
    displacement_model = DisplacementNet(base_channels=4, max_disp_px=5.0)
    history = train_fault_lstm(
        REFS, displacement_model, epochs=3, batch_size=2, device="cpu",
        checkpoint_path=str(ckpt), dataset_length=4, n_frames=6, patch_size=64,
        hidden_size=8, step=16, subset=16, search=3,
    )
    assert all(torch.isfinite(torch.tensor(loss_val)) for loss_val in history["loss"])
    assert history["loss"][-1] <= history["loss"][0]
    assert ckpt.exists()


def test_train_saves_a_loadable_checkpoint(tmp_path):
    from aidic.fault_lstm import load_fault_checkpoint
    ckpt = tmp_path / "fault_lstm.pt"
    displacement_model = DisplacementNet(base_channels=4, max_disp_px=5.0)
    train_fault_lstm(
        REFS, displacement_model, epochs=1, batch_size=2, device="cpu",
        checkpoint_path=str(ckpt), dataset_length=2, n_frames=6, patch_size=64,
        hidden_size=8, step=16, subset=16, search=3,
    )
    loaded = load_fault_checkpoint(str(ckpt), device="cpu")
    x = torch.randn(1, 6, 20)
    loaded.eval()
    with torch.no_grad():
        loaded(x)  # must not raise
