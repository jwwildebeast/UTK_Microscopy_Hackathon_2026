from pathlib import Path

import torch
from torch.utils.data import DataLoader

from aidic.device import DeviceLike, get_device
from aidic.fault_lstm import FaultLSTM, fault_loss, save_fault_checkpoint
from aidic.model import DisplacementNet
from aidic.sequence_dataset import SyntheticFaultDataset


def train_fault_lstm(
    reference_paths: list[str],
    displacement_model: DisplacementNet,
    epochs: int = 10,
    batch_size: int = 8,
    device: DeviceLike = "auto",
    checkpoint_path: str = "checkpoints/fault_lstm.pt",
    dataset_length: int = 200,
    n_frames: int = 30,
    horizon: int = 5,
    patch_size: int = 64,
    hidden_size: int = 32,
    num_layers: int = 1,
    step: int = 16,
    subset: int = 16,
    search: int = 3,
    pos_weight: float | None = None,
    lr: float = 1e-3,
    seed: int | None = 0,
) -> dict:
    device = get_device(device)
    displacement_model.to(device)

    dataset = SyntheticFaultDataset(
        reference_paths,
        displacement_model,
        device=device,
        n_frames=n_frames,
        horizon=horizon,
        patch_size=patch_size,
        length=dataset_length,
        step=step,
        subset=subset,
        search=search,
        seed=seed,
    )
    # Seed both the model's weight initialization and the DataLoader's
    # shuffle order, so that two calls with the same `seed` are fully
    # reproducible -- the dataset's own per-item RNG (seed + idx) was already
    # deterministic, but weight init and shuffle order were not.
    shuffle_generator = None
    if seed is not None:
        torch.manual_seed(seed)
        shuffle_generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=shuffle_generator)

    model = FaultLSTM(input_size=20, hidden_size=hidden_size, num_layers=num_layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {"loss": [], "device": str(device)}
    for _ in range(epochs):
        epoch_losses = []
        for batch in loader:
            features = batch["features"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            logits = model(features)
            loss = fault_loss(logits, labels, pos_weight=pos_weight)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())

        history["loss"].append(sum(epoch_losses) / len(epoch_losses))

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    save_fault_checkpoint(model, checkpoint_path, input_size=20, hidden_size=hidden_size, num_layers=num_layers)

    return history
