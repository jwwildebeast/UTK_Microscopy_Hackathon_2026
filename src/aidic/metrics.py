import time
from typing import Any, Callable

import numpy as np


def end_point_error(pred_u: np.ndarray, pred_v: np.ndarray, gt_u: np.ndarray, gt_v: np.ndarray, mask: np.ndarray | None = None) -> float:
    dist = np.sqrt((pred_u - gt_u) ** 2 + (pred_v - gt_v) ** 2)
    if mask is not None:
        return float(dist[mask.astype(bool)].mean())
    return float(dist.mean())


def rmse(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray | None = None) -> float:
    sq = (pred - gt) ** 2
    if mask is not None:
        sq = sq[mask.astype(bool)]
    return float(np.sqrt(sq.mean()))


def timed(fn: Callable, *args, **kwargs) -> tuple[Any, float]:
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return result, elapsed_ms
