import time

import numpy as np


def phase_correlation_shift(ref_patch: np.ndarray, cur_patch: np.ndarray) -> tuple[float, float, float]:
    h, w = ref_patch.shape
    f1 = np.fft.fft2(ref_patch)
    f2 = np.fft.fft2(cur_patch)
    cross = f2 * np.conj(f1)
    mag = np.abs(cross)
    mag = np.where(mag < 1e-12, 1e-12, mag)
    r = np.fft.ifft2(cross / mag).real

    peak_idx = np.unravel_index(np.argmax(r), r.shape)
    py, px = peak_idx
    peak_val = float(r[py, px])

    def _subpixel(axis_size: int, idx: int, get_val) -> float:
        prev_val = get_val((idx - 1) % axis_size)
        next_val = get_val((idx + 1) % axis_size)
        this_val = get_val(idx)
        denom = prev_val - 2 * this_val + next_val
        if abs(denom) < 1e-12:
            return 0.0
        return 0.5 * (prev_val - next_val) / denom

    dy_sub = _subpixel(h, py, lambda i: r[i, px])
    dx_sub = _subpixel(w, px, lambda i: r[py, i])

    dy = py + dy_sub
    dx = px + dx_sub
    if dy > h / 2:
        dy -= h
    if dx > w / 2:
        dx -= w

    confidence = float(np.clip(peak_val, 0.0, 1.0))
    return float(dx), float(dy), confidence


def grid_points(image_shape: tuple[int, int], step: int, margin: int) -> np.ndarray:
    h, w = image_shape
    xs = np.arange(margin, w - margin, step)
    ys = np.arange(margin, h - margin, step)
    xx, yy = np.meshgrid(xs, ys)
    return np.stack([xx.ravel(), yy.ravel()], axis=1)


def correlate_grid(ref: np.ndarray, cur: np.ndarray, step: int = 32, subset: int = 64, search: int = 12) -> dict:
    if ref.shape != cur.shape:
        raise ValueError(f"ref and cur must have the same shape, got {ref.shape} and {cur.shape}")
    if search >= subset // 2:
        raise ValueError(
            f"search ({search}) must be strictly less than subset // 2 ({subset // 2}): "
            "FFT phase correlation can only resolve displacement within +/-subset/2 "
            "before it wraps around, so a search this large guarantees silent aliasing "
            "for any true displacement near or beyond that range. Use a larger subset."
        )

    start = time.perf_counter()
    half_sub = subset // 2
    margin = half_sub + search
    points = grid_points(ref.shape, step, margin)

    n = len(points)
    us = np.empty(n, dtype=np.float32)
    vs = np.empty(n, dtype=np.float32)
    confidence = np.empty(n, dtype=np.float32)

    for i, (x, y) in enumerate(points):
        ref_patch = ref[y - half_sub : y + half_sub, x - half_sub : x + half_sub]
        cur_patch = cur[y - half_sub : y + half_sub, x - half_sub : x + half_sub]
        dx, dy, conf = phase_correlation_shift(ref_patch, cur_patch)
        if abs(dx) >= search or abs(dy) >= search:
            # A measurement at or beyond the configured search range cannot be
            # distinguished from a wrapped alias of a true displacement beyond
            # the subset's +/-subset/2 capture range: flag it as unreliable
            # rather than silently reporting a plausible-looking wrong answer.
            conf = 0.0
        us[i] = dx
        vs[i] = dy
        confidence[i] = conf

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return {"points": points, "u": us, "v": vs, "confidence": confidence, "elapsed_ms": elapsed_ms}
