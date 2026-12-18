import numpy as np
import torch
from torch.utils.data import Dataset

from aidic.io_utils import load_grayscale
from aidic.model import DisplacementNet
from aidic.pipeline import DeviceLike, process_frame
from aidic.sequence_features import featurize
from aidic.sequence_synth import make_synthetic_sequence


class SyntheticFaultDataset(Dataset):
    def __init__(
        self,
        reference_paths: list[str],
        displacement_model: DisplacementNet,
        device: DeviceLike = "cpu",
        n_frames: int = 30,
        horizon: int = 5,
        patch_size: int = 64,
        length: int = 500,
        max_disp_px_start: float = 2.0,
        max_disp_px_end: float = 8.0,
        length_scale_px: float = 60.0,
        fail_prob: float = 0.5,
        step: int = 16,
        subset: int = 16,
        search: int = 3,
        seed: int | None = 0,
    ):
        self.images = [load_grayscale(p) for p in reference_paths]
        self.displacement_model = displacement_model
        self.device = device
        self.n_frames = n_frames
        self.horizon = horizon
        self.patch_size = patch_size
        self.length = length
        self.max_disp_px_start = max_disp_px_start
        self.max_disp_px_end = max_disp_px_end
        self.length_scale_px = length_scale_px
        self.fail_prob = fail_prob
        self.step = step
        self.subset = subset
        self.search = search
        self.seed = seed if seed is not None else 0

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rng = np.random.default_rng(self.seed + idx)
        image = self.images[rng.integers(0, len(self.images))]
        h, w = image.shape
        ps = self.patch_size
        pad = int(np.ceil(self.max_disp_px_end)) + 8
        padded = ps + 2 * pad
        top = int(rng.integers(0, h - padded + 1))
        left = int(rng.integers(0, w - padded + 1))
        crop = image[top : top + padded, left : left + padded]

        sequence = make_synthetic_sequence(
            crop,
            rng,
            n_frames=self.n_frames,
            max_disp_px_start=self.max_disp_px_start,
            max_disp_px_end=self.max_disp_px_end,
            length_scale_px=self.length_scale_px,
            fail_prob=self.fail_prob,
            crack_region=(pad, pad + ps, pad, pad + ps),
            precursor_frames=self.horizon,
        )

        reference = sequence["reference"][pad : pad + ps, pad : pad + ps]
        current_frames = [f[pad : pad + ps, pad : pad + ps] for f in sequence["current_frames"]]
        fail_frame = sequence["fail_frame"]

        feature_rows = []
        prev_result = None
        for current_frame in current_frames:
            result = process_frame(
                self.displacement_model,
                self.device,
                reference,
                current_frame,
                step=self.step,
                subset=self.subset,
                search=self.search,
            )
            feature_rows.append(featurize(result, prev_result))
            prev_result = result
        features = np.stack(feature_rows).astype(np.float32)

        if fail_frame is None:
            labels = np.zeros(self.n_frames, dtype=np.float32)
        else:
            labels = (np.arange(self.n_frames) >= fail_frame - self.horizon).astype(np.float32)

        return {
            "features": torch.from_numpy(features).float(),
            "labels": torch.from_numpy(labels).float(),
        }
