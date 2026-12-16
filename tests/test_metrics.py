import time
import numpy as np
from aidic.metrics import end_point_error, rmse, timed

def test_end_point_error_known_value():
    pred_u = np.ones((2, 2)); pred_v = np.zeros((2, 2))
    gt_u = np.zeros((2, 2)); gt_v = np.zeros((2, 2))
    assert end_point_error(pred_u, pred_v, gt_u, gt_v) == 1.0

def test_rmse_known_value():
    pred = np.array([1.0, 2.0]); gt = np.array([0.0, 0.0])
    assert abs(rmse(pred, gt) - np.sqrt(2.5)) < 1e-9

def test_timed_returns_result_and_elapsed():
    result, elapsed_ms = timed(lambda x: x * 2, 21)
    assert result == 42
    assert elapsed_ms >= 0.0
