import torch
from aidic.model import DisplacementNet, displacement_loss, load_checkpoint

def test_output_shape():
    model = DisplacementNet()
    x = torch.rand(2, 2, 64, 64)
    out = model(x)
    assert out.shape == (2, 2, 64, 64)

def test_param_count_under_budget():
    model = DisplacementNet()
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params < 2_000_000

def test_loss_near_zero_when_pred_equals_constant_target():
    target = torch.zeros(1, 2, 32, 32)
    loss = displacement_loss(target, target)
    assert loss.item() < 1e-6

def test_output_is_bounded_by_max_disp_px():
    model = DisplacementNet(max_disp_px=20.0)
    with torch.no_grad():
        model.out_conv.weight.fill_(1e3)
        model.out_conv.bias.fill_(1e3)
    x = torch.rand(1, 2, 64, 64)
    out = model(x)
    assert torch.all(out.abs() <= 20.0 + 1e-4)


def test_load_checkpoint_restores_max_disp_px_and_weights(tmp_path):
    model = DisplacementNet(max_disp_px=17.0, base_channels=8)
    ckpt_path = tmp_path / "model.pt"
    torch.save(
        {"model_state_dict": model.state_dict(), "max_disp_px": 17.0, "base_channels": 8},
        ckpt_path,
    )
    loaded = load_checkpoint(ckpt_path, device="cpu")
    assert loaded.max_disp_px == 17.0
    x = torch.rand(1, 2, 32, 32)
    assert torch.allclose(loaded(x), model(x))


def test_tiny_overfit_reduces_loss():
    torch.manual_seed(0)
    model = DisplacementNet(base_channels=8)
    x = torch.rand(1, 2, 64, 64)
    target = torch.rand(1, 2, 64, 64) * 2 - 1
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    initial_loss = displacement_loss(model(x), target).item()
    for _ in range(50):
        opt.zero_grad()
        loss = displacement_loss(model(x), target)
        loss.backward()
        opt.step()
    final_loss = displacement_loss(model(x), target).item()
    assert final_loss < initial_loss * 0.5


def test_displacement_loss_ignores_masked_pixels():
    from aidic.model import displacement_loss
    target = torch.zeros(1, 2, 8, 8)
    pred = torch.zeros(1, 2, 8, 8)
    pred[..., :2, :] = 100.0                      # huge error, but only where masked out
    valid = torch.ones(1, 8, 8); valid[:, :2, :] = 0
    masked = displacement_loss(pred, target, smoothness_weight=0.0, valid=valid)
    assert torch.isclose(masked, torch.tensor(0.0))

def test_displacement_loss_all_valid_mask_equals_unmasked():
    from aidic.model import displacement_loss
    g = torch.Generator().manual_seed(0)
    pred, target = torch.randn(2, 2, 16, 16, generator=g), torch.randn(2, 2, 16, 16, generator=g)
    a = displacement_loss(pred, target)
    b = displacement_loss(pred, target, valid=torch.ones(2, 16, 16))
    assert torch.isclose(a, b)
