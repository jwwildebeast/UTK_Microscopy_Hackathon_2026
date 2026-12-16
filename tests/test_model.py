import torch
from aidic.model import DisplacementNet, displacement_loss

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
