import warnings

import pytest
import torch

import aidic.device as device_mod
from aidic.device import (
    available_devices,
    default_device,
    describe_device,
    get_device,
    synchronize,
)
from aidic.model import DisplacementNet, load_checkpoint


def _fake_hardware(monkeypatch, cuda=False, mps=False, n_cuda=1):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: n_cuda if cuda else 0)
    monkeypatch.setattr(device_mod, "_mps_available", lambda: mps)
    monkeypatch.delenv("AIDIC_DEVICE", raising=False)


@pytest.mark.parametrize(
    "cuda, mps, expected",
    [(True, False, "cuda"), (False, True, "mps"), (False, False, "cpu"), (True, True, "cuda")],
)
def test_auto_prefers_cuda_then_mps_then_cpu(monkeypatch, cuda, mps, expected):
    _fake_hardware(monkeypatch, cuda=cuda, mps=mps)
    assert get_device("auto").type == expected
    assert get_device(None).type == expected
    assert default_device() == expected
    assert available_devices()[-1] == "cpu"


def test_unavailable_request_falls_back_with_warning(monkeypatch):
    _fake_hardware(monkeypatch, cuda=False, mps=False)
    with pytest.warns(RuntimeWarning):
        assert get_device("cuda").type == "cpu"
    with pytest.warns(RuntimeWarning):
        assert get_device("mps").type == "cpu"


def test_out_of_range_cuda_index_falls_back(monkeypatch):
    _fake_hardware(monkeypatch, cuda=True, n_cuda=1)
    with pytest.warns(RuntimeWarning):
        assert get_device("cuda:3") == torch.device("cuda")


def test_cpu_always_available_without_warning(monkeypatch):
    _fake_hardware(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert get_device("CPU") == torch.device("cpu")
        assert get_device(torch.device("cpu")) == torch.device("cpu")


def test_env_var_overrides_auto(monkeypatch):
    _fake_hardware(monkeypatch, cuda=True)
    monkeypatch.setenv("AIDIC_DEVICE", "cpu")
    assert get_device("auto").type == "cpu"
    assert get_device("cuda").type == "cuda"


def test_synchronize_and_describe_on_cpu_are_safe():
    synchronize("cpu")
    synchronize(None)
    assert describe_device("cpu") == "cpu"


def test_checkpoint_round_trip_loads_on_resolved_device(tmp_path):
    model = DisplacementNet(base_channels=4, max_disp_px=7.0)
    path = tmp_path / "m.pt"
    torch.save(
        {"model_state_dict": model.state_dict(), "max_disp_px": 7.0, "base_channels": 4},
        path,
    )
    loaded = load_checkpoint(path, device="auto")
    assert next(loaded.parameters()).device.type == get_device("auto").type
    assert loaded.max_disp_px == 7.0
