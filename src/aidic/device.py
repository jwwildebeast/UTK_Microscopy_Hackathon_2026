"""Hardware-agnostic device selection.

Every function in this package that takes a ``device`` argument accepts any of:

- ``"auto"`` (or ``None``): pick the best available backend, in the order
  NVIDIA/AMD GPU (``"cuda"``) -> Apple Silicon GPU (``"mps"``) -> ``"cpu"``.
- An explicit backend string (``"cuda"``, ``"cuda:1"``, ``"mps"``, ``"cpu"``)
  or a ``torch.device``. If the requested backend isn't available on this
  machine, a warning is issued and the best available backend is used instead,
  so the same notebook/script runs unchanged on Windows, Linux, and macOS.

The ``AIDIC_DEVICE`` environment variable, if set, overrides ``"auto"`` (handy
for forcing CPU on a GPU machine without editing code, e.g.
``AIDIC_DEVICE=cpu pytest``).
"""

from __future__ import annotations

import os
import warnings

import torch

DeviceLike = str | torch.device | None


def _mps_available() -> bool:
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def available_devices() -> list[str]:
    """Backends usable on this machine, best first (always ends with ``"cpu"``)."""
    devices = []
    if torch.cuda.is_available():
        devices.append("cuda")
    if _mps_available():
        devices.append("mps")
    devices.append("cpu")
    return devices


def _is_available(device: torch.device) -> bool:
    if device.type == "cpu":
        return True
    if device.type == "cuda":
        if not torch.cuda.is_available():
            return False
        return device.index is None or device.index < torch.cuda.device_count()
    if device.type == "mps":
        return _mps_available()
    return False


def get_device(device: DeviceLike = "auto") -> torch.device:
    """Resolve ``device`` to a ``torch.device`` that actually exists here."""
    if device is None or (isinstance(device, str) and device.strip().lower() == "auto"):
        env = os.environ.get("AIDIC_DEVICE", "").strip()
        if env and env.lower() != "auto":
            return get_device(env)
        return torch.device(available_devices()[0])

    requested = torch.device(device.strip().lower() if isinstance(device, str) else device)
    if _is_available(requested):
        return requested

    fallback = torch.device(available_devices()[0])
    warnings.warn(
        f"Requested device '{requested}' is not available on this machine; "
        f"using '{fallback}' instead.",
        RuntimeWarning,
        stacklevel=2,
    )
    return fallback


def synchronize(device: DeviceLike) -> None:
    """Block until queued GPU work on ``device`` has finished.

    CUDA and MPS launch kernels asynchronously, so a wall-clock timer around a
    forward pass would otherwise measure only the launch, not the compute.
    No-op on CPU.
    """
    dev = torch.device(device) if device is not None else None
    if dev is None:
        return
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "mps":
        mps_mod = getattr(torch, "mps", None)
        if mps_mod is not None and hasattr(mps_mod, "synchronize"):
            mps_mod.synchronize()


def describe_device(device: DeviceLike = "auto") -> str:
    """Human-readable one-liner, e.g. for printing at the top of a notebook."""
    dev = get_device(device)
    if dev.type == "cuda":
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        return f"cuda:{idx} ({torch.cuda.get_device_name(idx)})"
    if dev.type == "mps":
        return "mps (Apple Silicon GPU)"
    return "cpu"
