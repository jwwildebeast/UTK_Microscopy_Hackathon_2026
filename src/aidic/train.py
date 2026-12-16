from pathlib import Path

import torch
from torch.utils.data import DataLoader

from aidic.dataset import SyntheticDICDataset
from aidic.device import default_device
from aidic.model import DisplacementNet, displacement_loss
from aidic.synth import SynthConfig


def train(
    reference_paths: list[str],
    epochs: int = 10,
    batch_size: int = 16,
    patch_size: int = 256,
    lr: float = 1e-3,
    device: str | None = None,
    checkpoint_path: str = "checkpoints/displacement_net.pt",
    dataset_length: int = 4000,
    max_disp_px: float = 6.0,
    length_scale_px: float = 60.0,
    num_workers: int = 0,
    shuffle: bool = True,
    synth_config: SynthConfig | None = None,
) -> dict:
    # device=None picks cuda > mps > cpu. num_workers > 0 generates synthetic
    # samples in parallel worker processes (the CPU-side warping, not the GPU,
    # is the training bottleneck); samples are seeded by index, so this does
    # not change the training data.
    if device is None:
        device = default_device()
    dataset = SyntheticDICDataset(
        reference_paths,
        patch_size=patch_size,
        length=dataset_length,
        max_disp_px=max_disp_px,
        length_scale_px=length_scale_px,
        synth_config=synth_config,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        # "spawn", not Linux's default "fork": forking a process that already
        # runs torch's threads can deadlock. spawn is also the macOS default.
        multiprocessing_context="spawn" if num_workers > 0 else None,
        pin_memory=str(device).startswith("cuda"),
    )

    model = DisplacementNet(max_disp_px=max_disp_px).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {"loss": []}
    for _ in range(epochs):
        epoch_losses = []
        for batch in loader:
            inputs = torch.cat([batch["I0"], batch["I1"]], dim=1).to(device)
            target = torch.stack([batch["u"], batch["v"]], dim=1).to(device)

            optimizer.zero_grad()
            pred = model(inputs)
            loss = displacement_loss(pred, target)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())

        history["loss"].append(sum(epoch_losses) / len(epoch_losses))

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "max_disp_px": max_disp_px,
            "base_channels": model.base_channels,
            "synth_config": (synth_config or SynthConfig()).to_dict(),
        },
        checkpoint_path,
    )

    return history
