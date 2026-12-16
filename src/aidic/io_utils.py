from pathlib import Path

import numpy as np
from PIL import Image


_HIGH_BIT_DEPTH_MODES = {"I", "I;16", "I;16B", "I;16L", "I;16N", "F"}


def load_grayscale(path: str | Path) -> np.ndarray:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with Image.open(path) as img:
        if img.mode in _HIGH_BIT_DEPTH_MODES:
            # Pillow's convert("L") clips (rather than scales) 16-bit/32-bit
            # integer and float pixel data down to 8 bits, which would
            # saturate a real 16-bit microscope image to near-white. Scale
            # by the image's own min/max instead so the full dynamic range
            # survives.
            arr = np.asarray(img, dtype=np.float64)
            lo, hi = arr.min(), arr.max()
            if hi - lo < 1e-12:
                return np.zeros_like(arr, dtype=np.float32)
            return ((arr - lo) / (hi - lo)).astype(np.float32)
        gray = img.convert("L")
        return np.asarray(gray, dtype=np.float32) / 255.0
