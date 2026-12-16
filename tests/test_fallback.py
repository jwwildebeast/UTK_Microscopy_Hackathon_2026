import numpy as np

from aidic.fallback import cnn_classical_confidence, fuse_with_classical_fallback


def _shifted_pair(dx=3, dy=-2, size=96, seed=0):
    rng = np.random.default_rng(seed)
    big = rng.normal(size=(size + 20, size + 20)).astype(np.float32)
    ref = big[10 : 10 + size, 10 : 10 + size]
    cur = big[10 - dy : 10 - dy + size, 10 - dx : 10 - dx + size]
    return ref, cur


def test_confidence_high_when_cnn_matches_classical_exactly():
    dx, dy = 3.0, -2.0
    ref, cur = _shifted_pair(dx=int(dx), dy=int(dy), size=96)
    u_cnn = np.full(ref.shape, dx, dtype=np.float32)
    v_cnn = np.full(ref.shape, dy, dtype=np.float32)

    result = cnn_classical_confidence(u_cnn, v_cnn, ref, cur, step=16, subset=32, search=8)

    # Ceiling here is classical's own per-point confidence (~0.76 for this
    # synthetic noise patch at a 32px subset), not 1.0 -- an exact-matching
    # CNN can only inherit that ceiling, not exceed it.
    assert result["confidence"].mean() > 0.6


def test_confidence_drops_when_cnn_disagrees_with_classical():
    dx, dy = 3.0, -2.0
    ref, cur = _shifted_pair(dx=int(dx), dy=int(dy), size=96)
    u_cnn_good = np.full(ref.shape, dx, dtype=np.float32)
    v_cnn_good = np.full(ref.shape, dy, dtype=np.float32)
    u_cnn_bad = np.full(ref.shape, dx + 15.0, dtype=np.float32)
    v_cnn_bad = np.full(ref.shape, dy - 15.0, dtype=np.float32)

    good = cnn_classical_confidence(u_cnn_good, v_cnn_good, ref, cur, step=16, subset=32, search=8)
    bad = cnn_classical_confidence(u_cnn_bad, v_cnn_bad, ref, cur, step=16, subset=32, search=8)

    assert bad["confidence"].mean() < good["confidence"].mean()
    assert bad["confidence"].mean() < 0.2


def test_fuse_with_classical_fallback_uses_classical_below_threshold():
    confidence_result = {
        "points": np.array([[0, 0], [1, 1], [2, 2]]),
        "confidence": np.array([0.9, 0.1, 0.5], dtype=np.float32),
        "classical_u": np.array([10.0, 20.0, 30.0], dtype=np.float32),
        "classical_v": np.array([-10.0, -20.0, -30.0], dtype=np.float32),
        "cnn_u_at_points": np.array([1.0, 2.0, 3.0], dtype=np.float32),
        "cnn_v_at_points": np.array([-1.0, -2.0, -3.0], dtype=np.float32),
    }

    fused = fuse_with_classical_fallback(confidence_result, threshold=0.5)

    # confidence 0.9 >= threshold -> keep CNN; 0.1 < threshold -> classical;
    # 0.5 == threshold -> not below, keep CNN
    assert np.allclose(fused["u"], [1.0, 20.0, 3.0])
    assert np.allclose(fused["v"], [-1.0, -20.0, -3.0])
    assert list(fused["fallback_mask"]) == [False, True, False]
