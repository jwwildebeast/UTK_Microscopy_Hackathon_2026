import numpy as np, pytest
from aidic.io_utils import load_grayscale

BMP = "AI_DIC/Referenz 2500 oben.bmp"
TIF = "AI_DIC/Referenz oben.tif"

def test_load_grayscale_normalizes_bmp():
    img = load_grayscale(BMP)
    assert img.dtype == np.float32
    assert img.shape == (1536, 2048)
    assert 0.0 <= img.min() and img.max() <= 1.0

def test_load_grayscale_normalizes_tif():
    img = load_grayscale(TIF)
    assert img.dtype == np.float32
    assert img.shape == (2304, 3072)
    assert 0.0 <= img.min() and img.max() <= 1.0

def test_load_grayscale_raises_on_missing_file():
    with pytest.raises(FileNotFoundError):
        load_grayscale("does/not/exist.tif")
