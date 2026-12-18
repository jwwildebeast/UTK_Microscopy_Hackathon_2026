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
        # Found via code review: at the original 0.6px/frame default, the
        # crack's contribution to the 20 patch-wide summary features was
        # smaller than ordinary sequence-to-sequence noise (Cohen's d ~0.3
        # for the most sensitive feature), so a failing sequence was not
        # reliably distinguishable from a non-failing one even with the
        # precursor timing fix. 2.0px/frame was chosen empirically: it stays
        # well under the crack-growth-scaled padding below (no boundary-
        # reflection contamination) while giving Cohen's d ~0.7-0.9 on
        # mean/min confidence, the most sensitive features. This default is
        # inherited by every caller of SyntheticFaultDataset, including the
        # unmodified train_fault_lstm.py, so both the LSTM and the new
        # polynomial ensemble benefit from the same data-level fix.
        crack_growth_px: float = 2.0,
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
        self.crack_growth_px = crack_growth_px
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
        # Pad must cover both the displacement ramp and the worst-case total
        # crack growth (crack_growth_px accumulates for up to n_frames + horizon
        # steps -- see sequence_synth.make_synthetic_sequence's schedule).
        # Found via code review: a fixed "+8" fudge factor let a large enough
        # crack_growth_px warp in content reflected from beyond the crop
        # (warp_image uses mode="reflect"), contaminating features with
        # boundary artifacts instead of a genuine localized discontinuity.
        pad = (
            int(np.ceil(self.max_disp_px_end))
            + int(np.ceil(self.crack_growth_px * (self.n_frames + self.horizon)))
            + 8
        )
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
            crack_growth_px=self.crack_growth_px,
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
