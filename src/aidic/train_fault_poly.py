import numpy as np

from aidic.fault_poly import FaultPolyEnsemble, FaultPolyModel, extrapolate_features
from aidic.pipeline import DeviceLike
from aidic.sequence_dataset import SyntheticFaultDataset


def train_fault_poly_member(
    sequences: list[tuple[np.ndarray, np.ndarray]],
    horizon: int,
    lookback: int = 10,
    degree: int = 2,
) -> FaultPolyModel:
    rows = []
    targets = []
    for features, labels in sequences:
        n_frames = features.shape[0]
        for i in range(n_frames):
            extrapolated = extrapolate_features(features[: i + 1], horizon, lookback, degree)
            rows.append(np.concatenate([[1.0], extrapolated]))
            targets.append(labels[i])
    x = np.array(rows, dtype=np.float64)
    y = np.array(targets, dtype=np.float64)
    weights, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
    return FaultPolyModel(weights=weights.astype(np.float32))


def train_fault_poly_ensemble(
    reference_paths: list[str],
    displacement_model,
    K: int = 4,
    dataset_length: int = 24,
    seed: int = 0,
    horizon: int = 5,
    lookback: int = 10,
    degree: int = 2,
    n_frames: int = 20,
    patch_size: int = 128,
    device: DeviceLike = "cpu",
    step: int = 16,
    subset: int = 32,
    search: int = 12,
) -> FaultPolyEnsemble:
    members = []
    for k in range(K):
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
            seed=seed + k * 10_000,
        )
        sequences = [
            (item["features"].numpy(), item["labels"].numpy()) for item in (dataset[i] for i in range(len(dataset)))
        ]
        members.append(train_fault_poly_member(sequences, horizon, lookback, degree))
    return FaultPolyEnsemble(members)
