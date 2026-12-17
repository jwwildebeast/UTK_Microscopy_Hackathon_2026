import torch
from aidic.fault_lstm import load_fault_checkpoint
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


def test_train_is_reproducible_given_seed(tmp_path):
    # Found via code review: without seeding torch's global RNG and the
    # DataLoader's shuffle order, two calls with the same `seed` produce
    # different weight initializations and shuffle orders, so "ensemble
    # members differ by distinct seeds" was mostly measuring unseeded
    # randomness rather than the intended, reproducible difference.
    ckpt_a = tmp_path / "a.pt"
    ckpt_b = tmp_path / "b.pt"
    # Shares one displacement_model: a freshly-constructed DisplacementNet
    # has randomly-initialized (unseeded) weights, which would make the two
    # training runs see different CNN features regardless of `seed`.
    displacement_model = DisplacementNet(base_channels=4, max_disp_px=5.0)
    common_kwargs = dict(
        epochs=2, batch_size=2, device="cpu", dataset_length=4, n_frames=6,
        patch_size=64, hidden_size=8, step=16, subset=16, search=3, seed=7,
    )
    train_fault_lstm(REFS, displacement_model, checkpoint_path=str(ckpt_a), **common_kwargs)
    train_fault_lstm(REFS, displacement_model, checkpoint_path=str(ckpt_b), **common_kwargs)

    model_a = load_fault_checkpoint(str(ckpt_a), device="cpu")
    model_b = load_fault_checkpoint(str(ckpt_b), device="cpu")
    model_a.eval()
    model_b.eval()
    x = torch.randn(1, 6, 20)
    with torch.no_grad():
        out_a = model_a(x)
        out_b = model_b(x)
    torch.testing.assert_close(out_a, out_b)
