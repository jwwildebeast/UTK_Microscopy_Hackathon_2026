import numpy as np, pytest
from PIL import Image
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

def test_load_grayscale_handles_16bit_tiff_without_clipping(tmp_path):
    # Pillow's convert("L") clips 32-bit-int/16-bit ("I" mode) pixel data
    # instead of scaling it, which would saturate a real 16-bit SEM image
    # (the task brief calls these "16-bit-capable") to near-white.
    path = tmp_path / "ramp16.tif"
    ramp = np.linspace(0, 65535, 100 * 100).reshape(100, 100).astype(np.int32)
    Image.fromarray(ramp, mode="I").save(path)

    img = load_grayscale(path)
    assert img.dtype == np.float32
    assert 0.0 <= img.min() and img.max() <= 1.0
    assert img.std() > 0.2  # a full-range ramp must not collapse near one value
    assert img.min() < 0.05 and img.max() > 0.95

def test_load_grayscale_raises_on_missing_file():
    with pytest.raises(FileNotFoundError):
        load_grayscale("does/not/exist.tif")
