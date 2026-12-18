import numpy as np
from aidic.model import DisplacementNet
from aidic.train_fault_poly import train_fault_poly_ensemble, train_fault_poly_member

REFS = ["AI_DIC/Referenz 2500 oben.bmp", "AI_DIC/Referenz oben.tif"]


def test_train_fault_poly_member_fits_a_toy_linear_signal():
    rng = np.random.default_rng(0)
    sequences = []
    for _ in range(20):
        n_frames = 15
        features = np.zeros((n_frames, 20), dtype=np.float32)
        ramps_up = rng.random() < 0.5
        if ramps_up:
            features[:, 6] = np.linspace(0, 5, n_frames)  # mean_von_mises ramps up
            labels = (np.arange(n_frames) >= n_frames - 5).astype(np.float32)
        else:
            labels = np.zeros(n_frames, dtype=np.float32)
        sequences.append((features, labels))

    model = train_fault_poly_member(sequences, horizon=5, lookback=10, degree=2)
    test_features = np.zeros((15, 20), dtype=np.float32)
    test_features[:, 6] = np.linspace(0, 5, 15)
    proba = model.predict_proba_sequence(test_features, horizon=5, lookback=10, degree=2)
    assert proba[-1] > 0.5  # learned: rising mean_von_mises predicts the positive label


def test_train_fault_poly_ensemble_is_reproducible_given_seed():
    # Shares one displacement_model between both calls: a freshly-constructed
    # DisplacementNet has randomly-initialized (unseeded) weights, which
    # would make the two training runs see different CNN features regardless
    # of `seed` -- the same confound already found and fixed for the LSTM
    # ensemble's own reproducibility test.
    model = DisplacementNet(base_channels=4, max_disp_px=5.0)
    common_kwargs = dict(K=2, dataset_length=4, seed=0, n_frames=10, patch_size=32, step=8, subset=16, search=6)
    ensemble_a = train_fault_poly_ensemble(REFS, model, **common_kwargs)
    ensemble_b = train_fault_poly_ensemble(REFS, model, **common_kwargs)
    for member_a, member_b in zip(ensemble_a.members, ensemble_b.members):
        np.testing.assert_array_equal(member_a.weights, member_b.weights)
