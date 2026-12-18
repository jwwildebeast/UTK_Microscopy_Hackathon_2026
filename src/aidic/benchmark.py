import numpy as np
import torch
from scipy.ndimage import zoom

from aidic.classical import correlate_grid
from aidic.dataset import SyntheticDICDataset
from aidic.device import DeviceLike, get_device, synchronize
from aidic.metrics import end_point_error, rmse, timed
from aidic.model import DisplacementNet
from aidic.strain import displacement_to_strain


def _dense_classical_field(classical_result: dict, out_shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    # correlate_grid only measures displacement on a sparse, evenly spaced
    # grid (margin excludes a border where a subset wouldn't fit). Upsampling
    # that coarse grid to the full image resolution is the same step the
    # live pipeline and notebook 05's real-image demo use before deriving
    # strain from a classical result, so strain is comparable to the CNN's
    # dense, per-pixel field.
    points = classical_result["points"]
    coarse_shape = (len(np.unique(points[:, 1])), len(np.unique(points[:, 0])))
    u_coarse = classical_result["u"].reshape(coarse_shape)
    v_coarse = classical_result["v"].reshape(coarse_shape)
    scale = (out_shape[0] / coarse_shape[0], out_shape[1] / coarse_shape[1])
    return zoom(u_coarse, scale, order=1), zoom(v_coarse, scale, order=1)


def _forward_synced(model, inputs, device):
    # GPU backends run asynchronously: without a sync, timed() would measure
    # only the kernel launch, making CUDA/MPS look unrealistically fast.
    out = model(inputs)
    synchronize(device)
    return out


def run_benchmark(
    model: DisplacementNet,
    reference_paths: list[str],
    n_samples: int = 50,
    patch_size: int = 256,
    device: DeviceLike = "auto",
    max_disp_px: float = 6.0,
    length_scale_px: float = 60.0,
) -> dict:
    device = get_device(device)
    is_strain_model = getattr(model, "predict_strain", False)
    dataset = SyntheticDICDataset(
        reference_paths,
        patch_size=patch_size,
        length=n_samples,
        seed=12345,
        max_disp_px=max_disp_px,
        length_scale_px=length_scale_px,
    )
    model = model.to(device)
    model.eval()

    # search must leave a comfortable margin under subset // 2 (classical.py
    # rejects configurations that don't, since FFT phase correlation aliases
    # beyond that range) — size subset from max_disp_px first, patch_size only
    # as a floor.
    search = max(2, int(np.ceil(max_disp_px)) + 2)
    subset = max(16, patch_size // 4, 2 * (search + 8))
    step = max(4, subset // 2)

    # One untimed warm-up pass: the first GPU call pays one-off kernel
    # compilation/allocation costs that aren't representative per-image latency.
    if device.type != "cpu" and n_samples > 0:
        warm = dataset[0]
        with torch.no_grad():
            _forward_synced(
                model, torch.cat([warm["I0"], warm["I1"]], dim=0).unsqueeze(0).to(device), device
            )

    classical_epes, classical_ms, classical_strain_errors = [], [], []
    learned_epes, learned_ms = [], []
    direct_strain_errors, derived_strain_errors = [], []

    for i in range(n_samples):
        sample = dataset[i]
        i0 = sample["I0"].squeeze(0).numpy()
        i1 = sample["I1"].squeeze(0).numpy()
        gt_u = sample["u"].numpy()
        gt_v = sample["v"].numpy()
        gt_strain = sample["strain"].numpy()

        result, elapsed_ms = timed(correlate_grid, i0, i1, step=step, subset=subset, search=search)
        points = result["points"]
        gt_u_at_points = gt_u[points[:, 1], points[:, 0]]
        gt_v_at_points = gt_v[points[:, 1], points[:, 0]]
        classical_epes.append(end_point_error(result["u"], result["v"], gt_u_at_points, gt_v_at_points))
        classical_ms.append(elapsed_ms)

        u_classical, v_classical = _dense_classical_field(result, gt_u.shape)
        classical_strain = displacement_to_strain(u_classical, v_classical)
        classical_strain_np = np.stack([classical_strain["exx"], classical_strain["eyy"], classical_strain["exy"]])
        classical_strain_errors.append(
            float(np.mean([rmse(classical_strain_np[c], gt_strain[c]) for c in range(3)]))
        )

        inputs = torch.cat([sample["I0"], sample["I1"]], dim=0).unsqueeze(0).to(device)
        with torch.no_grad():
            pred, pred_ms = timed(_forward_synced, model, inputs, device)
        if is_strain_model:
            pred_disp, pred_strain = pred
        else:
            pred_disp = pred
        pred_u = pred_disp[0, 0].cpu().numpy()
        pred_v = pred_disp[0, 1].cpu().numpy()
        learned_epes.append(end_point_error(pred_u, pred_v, gt_u, gt_v))
        learned_ms.append(pred_ms)

        if is_strain_model:
            pred_strain_np = pred_strain[0].cpu().numpy()
            derived = displacement_to_strain(pred_u, pred_v)
            derived_strain_np = np.stack([derived["exx"], derived["eyy"], derived["exy"]])
            direct_strain_errors.append(
                float(np.mean([rmse(pred_strain_np[c], gt_strain[c]) for c in range(3)]))
            )
            derived_strain_errors.append(
                float(np.mean([rmse(derived_strain_np[c], gt_strain[c]) for c in range(3)]))
            )

    result = {
        "classical": {
            "epe_px": float(np.mean(classical_epes)),
            "ms_per_image": float(np.mean(classical_ms)),
            "strain_rmse": float(np.mean(classical_strain_errors)),
        },
        "learned": {
            "epe_px": float(np.mean(learned_epes)),
            "ms_per_image": float(np.mean(learned_ms)),
        },
    }
    if is_strain_model:
        result["strain"] = {
            "direct_rmse": float(np.mean(direct_strain_errors)),
            "derived_rmse": float(np.mean(derived_strain_errors)),
            "classical_rmse": float(np.mean(classical_strain_errors)),
        }
    return result
