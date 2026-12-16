import numpy as np
import pytest
from scipy.ndimage import shift as nd_shift
from aidic.io_utils import load_grayscale
from aidic.classical import phase_correlation_shift, grid_points, correlate_grid

REF = load_grayscale("AI_DIC/Referenz 2500 oben.bmp")[400:656, 400:656]

def test_phase_correlation_recovers_subpixel_shift():
    shifted = nd_shift(REF, (-1.1, 2.37), order=3, mode="reflect")
    dx, dy, conf = phase_correlation_shift(REF, shifted)
    assert abs(dx - 2.37) < 0.2
    assert abs(dy - (-1.1)) < 0.2
    assert conf > 0.5

def test_phase_correlation_textureless_patch_low_confidence():
    flat = np.full((64, 64), 0.5, dtype=np.float32)
    _, _, conf = phase_correlation_shift(flat, flat.copy())
    assert conf < 0.3

def test_phase_correlation_large_shift_flagged_low_confidence():
    shifted = nd_shift(REF, (0, 100), order=3, mode="reflect")  # beyond typical search/subset
    _, _, conf = phase_correlation_shift(REF[:64, :64], shifted[:64, :64])
    assert conf < 0.5

def test_grid_points_bounds_and_count():
    pts = grid_points((128, 128), step=32, margin=16)
    assert pts.shape[1] == 2
    assert np.all(pts[:, 0] >= 16) and np.all(pts[:, 0] < 112)
    assert np.all(pts[:, 1] >= 16) and np.all(pts[:, 1] < 112)

def test_correlate_grid_recovers_uniform_shift():
    shifted = nd_shift(REF, (1.5, -0.8), order=3, mode="reflect")
    result = correlate_grid(REF, shifted, step=32, subset=48, search=10)
    assert abs(result["u"].mean() - (-0.8)) < 0.3
    assert abs(result["v"].mean() - 1.5) < 0.3
    assert result["elapsed_ms"] > 0

def test_correlate_grid_raises_on_shape_mismatch():
    with pytest.raises(ValueError):
        correlate_grid(REF, REF[:-10, :-10])

def test_correlate_grid_rejects_search_too_close_to_subset_capture_range():
    # FFT phase correlation can only ever resolve displacement within
    # +/-subset/2 before it wraps around; a search larger than that is a
    # misconfiguration that guarantees some points silently alias.
    with pytest.raises(ValueError):
        correlate_grid(REF, REF, step=32, subset=64, search=32)

def test_correlate_grid_flags_aliased_displacement_as_low_confidence():
    # True displacement (34px) exceeds the subset=64 capture range
    # (+/-32px), so it wraps to a plausible-looking -30px. The result must
    # not be reported with the same confidence as a genuine measurement.
    shifted = nd_shift(REF, (0, 34), order=3, mode="reflect")
    result = correlate_grid(REF, shifted, step=64, subset=64, search=20)
    assert result["confidence"].mean() < 0.1
