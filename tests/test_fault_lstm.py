import torch
from aidic.fault_lstm import FaultLSTM, FaultLSTMEnsemble, fault_loss, save_fault_checkpoint, load_fault_checkpoint


def test_forward_shape():
    model = FaultLSTM(input_size=20, hidden_size=8, num_layers=1)
    x = torch.randn(3, 12, 20)
    logits = model(x)
    assert logits.shape == (3, 12)


def test_fault_loss_is_scalar_and_decreases_toward_correct_logits():
    labels = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    wrong_logits = torch.tensor([[5.0, 5.0, -5.0, -5.0]])
    right_logits = torch.tensor([[-5.0, -5.0, 5.0, 5.0]])
    assert fault_loss(wrong_logits, labels).shape == ()
    assert fault_loss(right_logits, labels).item() < fault_loss(wrong_logits, labels).item()


def test_fault_loss_pos_weight_increases_loss_on_missed_positive():
    labels = torch.tensor([[1.0]])
    logits = torch.tensor([[-5.0]])  # confidently wrong on the one positive
    assert fault_loss(logits, labels, pos_weight=5.0).item() > fault_loss(logits, labels).item()


def test_checkpoint_roundtrip_preserves_predictions(tmp_path):
    model = FaultLSTM(input_size=20, hidden_size=8, num_layers=1)
    model.eval()
    x = torch.randn(2, 5, 20)
    with torch.no_grad():
        before = model(x)
    ckpt = tmp_path / "fault_lstm.pt"
    save_fault_checkpoint(model, str(ckpt), input_size=20, hidden_size=8, num_layers=1)
    loaded = load_fault_checkpoint(str(ckpt), device="cpu")
    loaded.eval()
    with torch.no_grad():
        after = loaded(x)
    torch.testing.assert_close(before, after)


def _members(k, input_size=20, hidden_size=8):
    return [FaultLSTM(input_size=input_size, hidden_size=hidden_size).eval() for _ in range(k)]


def test_predict_proba_shapes_and_range():
    ensemble = FaultLSTMEnsemble(_members(3))
    x = torch.randn(2, 6, 20)
    mean, std = ensemble.predict_proba(x)
    assert mean.shape == (2, 6)
    assert std.shape == (2, 6)
    assert torch.all(mean >= 0.0) and torch.all(mean <= 1.0)


def test_single_member_std_is_zero_not_nan():
    ensemble = FaultLSTMEnsemble(_members(1))
    x = torch.randn(2, 6, 20)
    _, std = ensemble.predict_proba(x)
    assert torch.all(std == 0.0)
    assert not torch.any(torch.isnan(std))


def test_mean_equals_manual_average_of_members():
    members = _members(2)
    ensemble = FaultLSTMEnsemble(members)
    x = torch.randn(1, 4, 20)
    with torch.no_grad():
        expected = torch.stack([torch.sigmoid(m(x)) for m in members]).mean(dim=0)
    mean, _ = ensemble.predict_proba(x)
    torch.testing.assert_close(mean, expected)
