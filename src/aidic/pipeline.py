import time
from typing import Callable, Literal

StrainSource = Literal["direct", "derived"]

import numpy as np
import torch

from aidic.calibration import to_physical_displacement
from aidic.device import DeviceLike, get_device
from aidic.fallback import cnn_classical_confidence, fuse_with_classical_fallback
from aidic.model import DisplacementNet
from aidic.strain import displacement_to_strain, principal_strains, von_mises_strain


def _resolve_device(model: DisplacementNet, device: DeviceLike) -> torch.device:
    """``None`` means "wherever the model already lives"; anything else
    (``"auto"``, ``"cuda"``, ``"mps"``, ``"cpu"``) goes through ``get_device``."""
    if device is None:
        try:
            return next(model.parameters()).device
        except StopIteration:
            return torch.device("cpu")
    return get_device(device)


def process_frame(
    model: DisplacementNet,
    device: DeviceLike,
    reference_image: np.ndarray,
    current_image: np.ndarray,
    pixel_size: float | None = None,
    confidence_threshold: float = 0.5,
    step: int = 32,
    subset: int = 64,
    search: int = 12,
    strain_source: StrainSource = "derived",
    strain_smoothing_px: float = 0.0,
) -> dict:
    if strain_source not in ("direct", "derived"):
        raise ValueError(f"strain_source must be 'direct' or 'derived', got {strain_source!r}")
    is_strain_model = getattr(model, "predict_strain", False)
    if strain_source == "direct" and not is_strain_model:
        raise ValueError("strain_source='direct' requires a model built with predict_strain=True")

    device = _resolve_device(model, device)
    model.to(device)  # no-op if already there
    # Cast to float32 on the host before transfer (MPS has no float64 support).
    inputs = torch.from_numpy(
        np.stack([reference_image, current_image]).astype(np.float32, copy=False)
    ).unsqueeze(0).to(device)

    # runtime_ms is the task brief's "computation time per image": it must
    # cover everything this function does per frame, not just the CNN
    # forward pass, since the confidence/fallback step below also runs once
    # per frame and is not free (it includes a classical correlation pass).
    start = time.perf_counter()
    with torch.no_grad():
        out = model(inputs)
    if is_strain_model:
        pred_disp, pred_strain = out
        pred_strain = pred_strain.cpu()
    else:
        pred_disp = out
    pred_disp = pred_disp.cpu()  # implicitly waits for async GPU work to finish
    u = pred_disp[0, 0].numpy()
    v = pred_disp[0, 1].numpy()

    confidence_result = cnn_classical_confidence(
        u, v, reference_image, current_image, step=step, subset=subset, search=search
    )
    confidence_grid = fuse_with_classical_fallback(confidence_result, threshold=confidence_threshold)

    # Sparse routing does not correct or validate the dense CNN output.
    if is_strain_model and strain_source == "direct":
        strain = {
            "exx": pred_strain[0, 0].numpy(),
            "eyy": pred_strain[0, 1].numpy(),
            "exy": pred_strain[0, 2].numpy(),
        }
    else:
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
    device: DeviceLike,
    reference_image: np.ndarray,
    current_images: list[np.ndarray],
    pixel_size: float | None = None,
    confidence_threshold: float = 0.5,
    on_frame: Callable[[dict], None] | None = None,
    step: int = 32,
    subset: int = 64,
    search: int = 12,
    strain_source: StrainSource = "derived",
    strain_smoothing_px: float = 0.0,
) -> list[dict]:
    device = _resolve_device(model, device)  # resolve once, not per frame
    model.to(device)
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
            strain_source=strain_source,
            strain_smoothing_px=strain_smoothing_px,
        )
        result["frame_index"] = i
        results.append(result)
        if on_frame is not None:
            on_frame(result)
    return results
