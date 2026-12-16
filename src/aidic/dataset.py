import numpy as np
import torch
from torch.utils.data import Dataset

from aidic.io_utils import load_grayscale
from aidic.synth import make_synthetic_pair


class SyntheticDICDataset(Dataset):
    def __init__(
        self,
        reference_paths: list[str],
        patch_size: int = 256,
        length: int = 4000,
        max_disp_px: float = 6.0,
        length_scale_px: float = 60.0,
        seed: int | None = 0,
    ):
        self.images = [load_grayscale(p) for p in reference_paths]
        self.patch_size = patch_size
        self.length = length
        self.max_disp_px = max_disp_px
        self.length_scale_px = length_scale_px
        self.seed = seed if seed is not None else 0

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rng = np.random.default_rng(self.seed + idx)
        image = self.images[rng.integers(0, len(self.images))]
        h, w = image.shape
        ps = self.patch_size
        top = int(rng.integers(0, h - ps + 1))
        left = int(rng.integers(0, w - ps + 1))
        crop = image[top : top + ps, left : left + ps]

        sample = make_synthetic_pair(crop, rng, max_disp_px=self.max_disp_px, length_scale_px=self.length_scale_px)

        return {
            "I0": torch.from_numpy(sample["I0"]).unsqueeze(0).float(),
            "I1": torch.from_numpy(sample["I1"]).unsqueeze(0).float(),
            "u": torch.from_numpy(sample["u"]).float(),
            "v": torch.from_numpy(sample["v"]).float(),
        }
