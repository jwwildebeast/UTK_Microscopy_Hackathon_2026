import numpy as np


def fit_trend_and_extrapolate(history: np.ndarray, horizon: int, degree: int = 1) -> float:
    if len(history) < degree + 1:
        return float(history[-1])
    x = np.arange(len(history))
    coeffs = np.polyfit(x, history, deg=degree)
    return float(np.polyval(coeffs, len(history) - 1 + horizon))


def extrapolate_features(
    feature_history: np.ndarray, horizon: int, lookback: int = 10, degree: int = 1
) -> np.ndarray:
    window = feature_history[-lookback:]
    n_features = window.shape[1]
    return np.array(
        [fit_trend_and_extrapolate(window[:, j], horizon, degree) for j in range(n_features)],
        dtype=np.float32,
    )


class FaultPolyModel:
    def __init__(self, weights: np.ndarray, horizon: int | None = None, lookback: int = 10, degree: int = 1):
        self.weights = weights
        self.horizon = horizon
        self.lookback = lookback
        self.degree = degree

    def predict_proba_sequence(
        self,
        features: np.ndarray,
        horizon: int | None = None,
        lookback: int | None = None,
        degree: int | None = None,
    ) -> np.ndarray:
        horizon = self.horizon if horizon is None else horizon
        lookback = self.lookback if lookback is None else lookback
        degree = self.degree if degree is None else degree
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
        self,
        features: np.ndarray,
        horizon: int | None = None,
        lookback: int | None = None,
        degree: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        probas = np.stack(
            [member.predict_proba_sequence(features, horizon, lookback, degree) for member in self.members]
        )
        return probas.mean(axis=0), probas.std(axis=0)
