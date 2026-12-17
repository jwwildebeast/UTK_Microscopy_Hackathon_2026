import numpy as np

_BASE_NAMES = [
    "mean_exx",
    "std_exx",
    "mean_eyy",
    "std_eyy",
    "mean_exy",
    "std_exy",
    "mean_von_mises",
    "max_von_mises",
    "mean_confidence",
    "min_confidence",
]

FEATURE_NAMES: list[str] = _BASE_NAMES + [f"delta_{name}" for name in _BASE_NAMES]


def _base_features(result: dict) -> np.ndarray:
    exx = result["strain"]["exx"]
    eyy = result["strain"]["eyy"]
    exy = result["strain"]["exy"]
    von_mises = result["von_mises"]
    confidence = result["confidence_grid"]["confidence"]

    return np.array(
        [
            exx.mean(),
            exx.std(),
            eyy.mean(),
            eyy.std(),
            exy.mean(),
            exy.std(),
            von_mises.mean(),
            von_mises.max(),
            confidence.mean(),
            confidence.min(),
        ],
        dtype=np.float32,
    )


def featurize(result: dict, prev_result: dict | None = None) -> np.ndarray:
    base = _base_features(result)
    if prev_result is None:
        delta = np.zeros(10, dtype=np.float32)
    else:
        delta = base - _base_features(prev_result)
    return np.concatenate([base, delta]).astype(np.float32)
