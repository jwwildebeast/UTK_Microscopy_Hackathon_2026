import time
from typing import Callable

import numpy as np
import torch

from aidic.calibration import to_physical_displacement
from aidic.fallback import cnn_classical_confidence, fuse_with_classical_fallback
from aidic.model import DisplacementNet
from aidic.strain import displacement_to_strain, principal_strains, von_mises_strain


def process_frame(
    model: DisplacementNet,
    device: str,
    reference_image: np.ndarray,
    current_image: np.ndarray,
    pixel_size: float | None = None,
    confidence_threshold: float = 0.5,
    step: int = 32,
    subset: int = 64,
    search: int = 12,
    strain_smoothing_px: float = 0.0,
) -> dict:
    inputs = torch.from_numpy(np.stack([reference_image, current_image])).unsqueeze(0).float().to(device)

    # runtime_ms is the task brief's "computation time per image": it must
    # cover everything this function does per frame, not just the CNN
    # forward pass, since the confidence/fallback step below also runs once
    # per frame and is not free (it includes a classical correlation pass).
    start = time.perf_counter()
    with torch.no_grad():
        pred = model(inputs)
    u = pred[0, 0].cpu().numpy()
    v = pred[0, 1].cpu().numpy()

    confidence_result = cnn_classical_confidence(
        u, v, reference_image, current_image, step=step, subset=subset, search=search
    )
    confidence_grid = fuse_with_classical_fallback(confidence_result, threshold=confidence_threshold)

    strain = displacement_to_strain(u, v, smoothing_px=strain_smoothing_px)
    e1, e2 = principal_strains(strain["exx"], strain["eyy"], strain["exy"])
    von_mises = von_mises_strain(strain["exx"], strain["eyy"], strain["exy"])
    runtime_ms = (time.perf_counter() - start) * 1000.0

    result = {
        "u": u,
        "v": v,
        "strain": strain,
        "principal": (e1, e2),
        "von_mises": von_mises,
        "confidence_grid": confidence_grid,
        "runtime_ms": runtime_ms,
    }
    if pixel_size is not None:
        u_um, v_um = to_physical_displacement(u, v, pixel_size)
        result["u_um"] = u_um
        result["v_um"] = v_um
    return result


def run_live_pipeline(
    model: DisplacementNet,
    device: str,
    reference_image: np.ndarray,
    current_images: list[np.ndarray],
    pixel_size: float | None = None,
    confidence_threshold: float = 0.5,
    on_frame: Callable[[dict], None] | None = None,
    step: int = 32,
    subset: int = 64,
    search: int = 12,
    strain_smoothing_px: float = 0.0,
) -> list[dict]:
    results = []
    for i, current_image in enumerate(current_images):
        result = process_frame(
            model,
            device,
            reference_image,
            current_image,
            pixel_size=pixel_size,
            confidence_threshold=confidence_threshold,
            step=step,
            subset=subset,
            search=search,
            strain_smoothing_px=strain_smoothing_px,
        )
        result["frame_index"] = i
        results.append(result)
        if on_frame is not None:
            on_frame(result)
    return results
