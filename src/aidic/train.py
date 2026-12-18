from pathlib import Path

import torch
from torch.utils.data import DataLoader

from aidic.dataset import SyntheticDICDataset
from aidic.device import DeviceLike, default_device, get_device
from aidic.model import DisplacementNet, displacement_loss, displacement_strain_loss
from aidic.synth import SynthConfig


def train(
    reference_paths: list[str],
    epochs: int = 10,
    batch_size: int = 16,
    patch_size: int = 256,
    lr: float = 1e-3,
    device: DeviceLike = None,
    checkpoint_path: str = "checkpoints/displacement_net.pt",
    dataset_length: int = 4000,
    max_disp_px: float = 6.0,
    length_scale_px: float = 60.0,
    num_workers: int = 0,
    predict_strain: bool = False,
    strain_weight: float = 1.0,
    shuffle: bool = True,
    synth_config: SynthConfig | None = None,
) -> dict:
    """Train DisplacementNet on synthetic data.

    ``device=None`` and ``device="auto"`` select CUDA -> MPS -> CPU. Positive
    ``num_workers`` parallelizes synthetic-data generation across CPU processes.
    """
    if device is None:
        device = default_device()
    device = get_device(device)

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
        # Avoid deadlocks when torch workers coexist with GPU threads and use the
        # portable context required by Windows and macOS.
        multiprocessing_context="spawn" if num_workers > 0 else None,
        pin_memory=(device.type == "cuda"),
    )

    model = DisplacementNet(max_disp_px=max_disp_px, predict_strain=predict_strain).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    non_blocking = device.type == "cuda"

    history = {"loss": [], "device": str(device)}
    for _ in range(epochs):
        epoch_losses = []
        for batch in loader:
            inputs = torch.cat([batch["I0"], batch["I1"]], dim=1).to(
                device, non_blocking=non_blocking
            )
            target_disp = torch.stack([batch["u"], batch["v"]], dim=1).to(
                device, non_blocking=non_blocking
            )
            valid = batch["valid"].to(device, non_blocking=non_blocking) if "valid" in batch else None

            optimizer.zero_grad()
            if predict_strain:
                target_strain = batch["strain"].to(device, non_blocking=non_blocking)
                pred_disp, pred_strain = model(inputs)
                loss = displacement_strain_loss(
                    pred_disp, pred_strain, target_disp, target_strain,
                    strain_weight=strain_weight, valid=valid,
                )
            else:
                pred = model(inputs)
                loss = displacement_loss(pred, target_disp, valid=valid)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())

        history["loss"].append(sum(epoch_losses) / len(epoch_losses))

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(
        {
            "model_state_dict": state_dict,
            "max_disp_px": max_disp_px,
            "base_channels": model.base_channels,
            "predict_strain": predict_strain,
            "synth_config": (synth_config or SynthConfig()).to_dict(),
        },
        checkpoint_path,
    )

    return history
