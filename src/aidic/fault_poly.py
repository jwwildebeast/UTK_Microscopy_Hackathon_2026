import numpy as np


def fit_trend_and_extrapolate(history: np.ndarray, horizon: int, degree: int = 2) -> float:
    if len(history) < degree + 1:
        return float(history[-1])
    x = np.arange(len(history))
    coeffs = np.polyfit(x, history, deg=degree)
    return float(np.polyval(coeffs, len(history) - 1 + horizon))


def extrapolate_features(
    feature_history: np.ndarray, horizon: int, lookback: int = 10, degree: int = 2
) -> np.ndarray:
    window = feature_history[-lookback:]
    n_features = window.shape[1]
    return np.array(
        [fit_trend_and_extrapolate(window[:, j], horizon, degree) for j in range(n_features)],
        dtype=np.float32,
    )


class FaultPolyModel:
    def __init__(self, weights: np.ndarray):
        self.weights = weights

    def predict_proba_sequence(
        self, features: np.ndarray, horizon: int, lookback: int = 10, degree: int = 2
    ) -> np.ndarray:
        n_frames = features.shape[0]
        probas = np.empty(n_frames, dtype=np.float32)
        for i in range(n_frames):
            extrapolated = extrapolate_features(features[: i + 1], horizon, lookback, degree)
            row = np.concatenate([[1.0], extrapolated]).astype(np.float32)
            probas[i] = np.clip(row @ self.weights, 0.0, 1.0)
        return probas


class FaultPolyEnsemble:
    def __init__(self, members: list[FaultPolyModel]):
        self.members = members

    def predict_proba(
        self, features: np.ndarray, horizon: int, lookback: int = 10, degree: int = 2
    ) -> tuple[np.ndarray, np.ndarray]:
        probas = np.stack(
            [member.predict_proba_sequence(features, horizon, lookback, degree) for member in self.members]
        )
        return probas.mean(axis=0), probas.std(axis=0)
