import numpy as np
import pytest

from aidic.fault_poly import (
    FaultPolyEnsemble,
    FaultPolyModel,
    extrapolate_features,
    fit_trend_and_extrapolate,
)


def test_fit_trend_and_extrapolate_exact_on_perfectly_linear_history():
    history = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    result = fit_trend_and_extrapolate(history, horizon=3, degree=2)
    assert result == pytest.approx(8.0)  # linear trend continues: 5.0 + 3*1.0


def test_fit_trend_and_extrapolate_falls_back_on_short_history():
    history = np.array([2.0, 7.0])  # degree=2 needs >= 3 points
    result = fit_trend_and_extrapolate(history, horizon=5, degree=2)
    assert result == pytest.approx(7.0)  # last observed value, unchanged


def test_extrapolate_features_shape_and_per_column_independence():
    feature_history = np.zeros((6, 20), dtype=np.float32)
    feature_history[:, 0] = [1, 2, 3, 4, 5, 6]  # linear trend in column 0
    # every other column stays 0
    result = extrapolate_features(feature_history, horizon=2, lookback=10, degree=2)
    assert result.shape == (20,)
    assert result[0] == pytest.approx(8.0)
    assert np.allclose(result[1:], 0.0)


def test_fault_poly_model_predict_proba_sequence_shape_and_range():
    model = FaultPolyModel(weights=np.zeros(21, dtype=np.float32))
    features = np.random.default_rng(0).normal(size=(15, 20)).astype(np.float32)
    proba = model.predict_proba_sequence(features, horizon=5)
    assert proba.shape == (15,)
    assert np.all((proba >= 0) & (proba <= 1))


def test_fault_poly_model_remembers_its_own_training_hyperparameters():
    # Found via code review: nothing previously stopped predict_proba_sequence
    # from being called with different horizon/lookback/degree than the model
    # was trained with, silently producing meaningless predictions. The model
    # now remembers what it was trained with and uses that by default.
    model = FaultPolyModel(weights=np.zeros(21, dtype=np.float32), horizon=7, lookback=4, degree=1)
    assert model.horizon == 7
    assert model.lookback == 4
    assert model.degree == 1
    features = np.random.default_rng(0).normal(size=(15, 20)).astype(np.float32)
    proba_default = model.predict_proba_sequence(features)  # uses stored horizon/lookback/degree
    proba_explicit = model.predict_proba_sequence(features, horizon=7, lookback=4, degree=1)
    np.testing.assert_array_equal(proba_default, proba_explicit)


def test_fault_poly_ensemble_mean_and_std_shapes():
    models = [FaultPolyModel(weights=np.random.default_rng(i).normal(size=21).astype(np.float32)) for i in range(3)]
    ensemble = FaultPolyEnsemble(models)
    features = np.random.default_rng(0).normal(size=(10, 20)).astype(np.float32)
    mean_proba, std_proba = ensemble.predict_proba(features, horizon=5)
    assert mean_proba.shape == (10,)
    assert std_proba.shape == (10,)


def test_fault_poly_ensemble_std_is_zero_at_k_equals_one():
    model = FaultPolyModel(weights=np.zeros(21, dtype=np.float32))
    ensemble = FaultPolyEnsemble([model])
    features = np.random.default_rng(0).normal(size=(10, 20)).astype(np.float32)
    _, std_proba = ensemble.predict_proba(features, horizon=5)
    assert np.all(std_proba == 0.0)
