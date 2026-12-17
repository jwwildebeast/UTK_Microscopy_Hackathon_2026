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
        "classical_confidence": classical["confidence"],
        "classical_u": classical["u"],
        "classical_v": classical["v"],
        "cnn_u_at_points": u_cnn_at_points.astype(np.float32),
        "cnn_v_at_points": v_cnn_at_points.astype(np.float32),
    }


def fuse_with_classical_fallback(
    confidence_result: dict,
    threshold: float = 0.5,
    *,
    classical_threshold: float | None = None,
) -> dict:
    """Use an agreed CNN estimate, a reliable classical value, or no value.

    The combined agreement score and the classical measurement's own
    confidence are different gates. Missing sparse values are NaN.
    """
    if classical_threshold is None:
        classical_threshold = threshold
    if not (0.0 <= threshold <= 1.0 and 0.0 <= classical_threshold <= 1.0):
        raise ValueError("confidence thresholds must be between 0 and 1")

    confidence = confidence_result["confidence"]
    classical_confidence = confidence_result["classical_confidence"]
    classical_u, classical_v = confidence_result["classical_u"], confidence_result["classical_v"]
    cnn_u, cnn_v = confidence_result["cnn_u_at_points"], confidence_result["cnn_v_at_points"]
    classical_valid = (
        np.isfinite(classical_confidence) & (classical_confidence > 0.0)
        & (classical_confidence >= classical_threshold)
        & np.isfinite(classical_u) & np.isfinite(classical_v)
    )
    cnn_valid = (
        classical_valid & np.isfinite(confidence) & (confidence >= threshold)
        & np.isfinite(cnn_u) & np.isfinite(cnn_v)
    )
    fallback_mask = classical_valid & ~cnn_valid
    return {
        "points": confidence_result["points"],
        "u": np.where(cnn_valid, cnn_u, np.where(fallback_mask, classical_u, np.nan)).astype(np.float32),
        "v": np.where(cnn_valid, cnn_v, np.where(fallback_mask, classical_v, np.nan)).astype(np.float32),
        "confidence": confidence,
        "classical_confidence": classical_confidence,
        "fallback_mask": fallback_mask,
        "valid_mask": cnn_valid | fallback_mask,
    }
