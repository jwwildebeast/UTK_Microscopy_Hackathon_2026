import numpy as np
import torch
from torch.utils.data import Dataset

from aidic.io_utils import load_grayscale
from aidic.synth import SynthConfig, make_synthetic_pair


class SyntheticDICDataset(Dataset):
    def __init__(
        self,
        reference_paths: list[str],
        patch_size: int = 256,
        length: int = 4000,
        max_disp_px: float = 6.0,
        length_scale_px: float = 60.0,
        seed: int | None = 0,
        synth_config: SynthConfig | None = None,
    ):
        self.images = [load_grayscale(p) for p in reference_paths]
        self.patch_size = patch_size
        self.length = length
        self.max_disp_px = max_disp_px
        self.length_scale_px = length_scale_px
        self.seed = seed if seed is not None else 0
        self.synth_config = synth_config

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rng = np.random.default_rng(self.seed + idx)
        image = self.images[rng.integers(0, len(self.images))]
        h, w = image.shape
        ps = self.patch_size
        # Crop with a margin beyond max_disp_px (covering the shear-band/crack
        # additions on top of the clipped smooth field too) so every pixel
        # warp_image samples for the final patch stays inside the cropped
        # region. Without this, map_coordinates' boundary handling mirrors
        # in fake content near the patch edges whenever a pixel's true
        # source location falls outside the (unpadded) crop, and that
        # mirrored content is then paired with a displacement label that
        # does not describe it.
        pad = int(np.ceil(self.max_disp_px)) + 8
        padded = ps + 2 * pad
        top = int(rng.integers(0, h - padded + 1))
        left = int(rng.integers(0, w - padded + 1))
        crop = image[top : top + padded, left : left + padded]

        kwargs = {"max_disp_px": self.max_disp_px, "length_scale_px": self.length_scale_px}
        if self.synth_config is not None:
            kwargs["config"] = self.synth_config
        sample = make_synthetic_pair(crop, rng, **kwargs)

        i0 = sample["I0"][pad : pad + ps, pad : pad + ps]
        i1 = sample["I1"][pad : pad + ps, pad : pad + ps]
        u = sample["u"][pad : pad + ps, pad : pad + ps]
        v = sample["v"][pad : pad + ps, pad : pad + ps]
        exx = sample["exx"][pad : pad + ps, pad : pad + ps]
        eyy = sample["eyy"][pad : pad + ps, pad : pad + ps]
        exy = sample["exy"][pad : pad + ps, pad : pad + ps]
        valid = sample["valid"][pad : pad + ps, pad : pad + ps]

        return {
            "I0": torch.from_numpy(i0).unsqueeze(0).float(),
            "I1": torch.from_numpy(i1).unsqueeze(0).float(),
            "u": torch.from_numpy(u).float(),
            "v": torch.from_numpy(v).float(),
            "strain": torch.from_numpy(np.stack([exx, eyy, exy])).float(),
            "valid": torch.from_numpy(valid).float(),
        }
