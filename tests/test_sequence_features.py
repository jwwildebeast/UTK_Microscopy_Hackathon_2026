import numpy as np
from aidic.model import DisplacementNet
from aidic.pipeline import process_frame
from aidic.sequence_features import FEATURE_NAMES, featurize


def _tiny_model():
    return DisplacementNet(base_channels=4, max_disp_px=5.0)


def _tiny_result(seed=0, size=64):
    rng = np.random.default_rng(seed)
    ref = rng.normal(size=(size, size)).astype(np.float32)
    cur = rng.normal(size=(size, size)).astype(np.float32)
    return process_frame(_tiny_model(), "cpu", ref, cur, step=16, subset=16, search=3)


def test_feature_names_length_matches_output_shape():
    assert len(FEATURE_NAMES) == 20
    assert len(set(FEATURE_NAMES)) == 20


def test_featurize_returns_fixed_length_float32_vector():
    out = featurize(_tiny_result())
    assert out.shape == (20,)
    assert out.dtype == np.float32


def test_featurize_without_prev_result_zeros_the_delta_half():
    out = featurize(_tiny_result())
    np.testing.assert_array_equal(out[10:], np.zeros(10, dtype=np.float32))


def test_featurize_with_prev_result_fills_nonzero_deltas_when_inputs_differ():
    r1 = _tiny_result(seed=1)
    r2 = _tiny_result(seed=2)
    out = featurize(r2, prev_result=r1)
    base_2 = featurize(r2)[:10]
    base_1 = featurize(r1)[:10]
    np.testing.assert_allclose(out[10:], base_2 - base_1, atol=1e-5)


def test_featurize_base_values_match_direct_numpy_reduction():
    result = _tiny_result()
    out = featurize(result)
    conf = result["confidence_grid"]["confidence"]
    assert out[0] == np.float32(result["strain"]["exx"].mean())
    assert out[8] == np.float32(conf.mean())
    assert out[9] == np.float32(conf.min())
