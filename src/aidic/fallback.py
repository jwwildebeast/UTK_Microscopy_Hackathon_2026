import numpy as np

from aidic.classical import correlate_grid


def cnn_classical_confidence(
    u_cnn: np.ndarray,
    v_cnn: np.ndarray,
    image0: np.ndarray,
    image1: np.ndarray,
    step: int = 32,
    subset: int = 64,
    search: int = 12,
    agree_px: float = 2.0,
) -> dict:
    # Confidence in the CNN's dense prediction, estimated from how well it
    # agrees with an independent classical measurement at a sparse grid of
    # points. Classical's own per-point confidence gates this too, since a
    # classical measurement that is itself unreliable (e.g. aliased, or at
    # the search boundary) says nothing about whether the CNN is right.
    classical = correlate_grid(image0, image1, step=step, subset=subset, search=search)
    points = classical["points"]
    u_cnn_at_points = u_cnn[points[:, 1], points[:, 0]]
    v_cnn_at_points = v_cnn[points[:, 1], points[:, 0]]

    disagreement = np.sqrt((u_cnn_at_points - classical["u"]) ** 2 + (v_cnn_at_points - classical["v"]) ** 2)
    agreement_factor = np.exp(-disagreement / agree_px)
    confidence = (classical["confidence"] * agreement_factor).astype(np.float32)

    return {
        "points": points,
        "confidence": confidence,
        "classical_u": classical["u"],
        "classical_v": classical["v"],
        "cnn_u_at_points": u_cnn_at_points.astype(np.float32),
        "cnn_v_at_points": v_cnn_at_points.astype(np.float32),
    }


def fuse_with_classical_fallback(confidence_result: dict, threshold: float = 0.5) -> dict:
    confidence = confidence_result["confidence"]
    fallback_mask = confidence < threshold
    u_fused = np.where(fallback_mask, confidence_result["classical_u"], confidence_result["cnn_u_at_points"])
    v_fused = np.where(fallback_mask, confidence_result["classical_v"], confidence_result["cnn_v_at_points"])
    return {
        "points": confidence_result["points"],
        "u": u_fused.astype(np.float32),
        "v": v_fused.astype(np.float32),
        "confidence": confidence,
        "fallback_mask": fallback_mask,
    }
