import torch


def default_device() -> str:
    """Best available torch device: NVIDIA/AMD GPU ("cuda"), Apple Silicon GPU ("mps"), else "cpu"."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
