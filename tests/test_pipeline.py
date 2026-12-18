import numpy as np
import torch

from aidic.model import DisplacementNet
from aidic.pipeline import process_frame, run_live_pipeline


def _tiny_model():
    return DisplacementNet(base_channels=4, max_disp_px=5.0)


def _tiny_images(seed=0, size=64):
    rng = np.random.default_rng(seed)
    ref = rng.normal(size=(size, size)).astype(np.float32)
    cur = rng.normal(size=(size, size)).astype(np.float32)
    return ref, cur


def test_process_frame_returns_expected_keys_and_shapes():
    model = _tiny_model()
    ref, cur = _tiny_images()

    result = process_frame(
        model, "cpu", ref, cur,
        step=16, subset=16, search=3,
    )

    for key in ("u", "v", "strain", "principal", "von_mises", "confidence_grid", "runtime_ms"):
        assert key in result
    assert result["u"].shape == ref.shape
    assert result["v"].shape == ref.shape
    assert result["strain"]["exx"].shape == ref.shape
    assert result["von_mises"].shape == ref.shape
    e1, e2 = result["principal"]
    assert e1.shape == ref.shape and e2.shape == ref.shape
    assert result["runtime_ms"] >= 0.0


def test_process_frame_default_strain_source_is_derived_for_strain_model():
    from aidic.strain import displacement_to_strain
    torch.manual_seed(0)
    model = DisplacementNet(base_channels=4, max_disp_px=5.0, predict_strain=True)
    ref, cur = _tiny_images()
    result = process_frame(model, "cpu", ref, cur, step=16, subset=16, search=3)
    expected = displacement_to_strain(result["u"], result["v"])
    assert np.allclose(result["strain"]["exx"], expected["exx"])


def test_process_frame_direct_strain_uses_model_strain_channels():
    torch.manual_seed(0)
    model = DisplacementNet(base_channels=4, max_disp_px=5.0, predict_strain=True)
    ref, cur = _tiny_images()
    direct = process_frame(model, "cpu", ref, cur, step=16, subset=16, search=3, strain_source="direct")
    derived = process_frame(model, "cpu", ref, cur, step=16, subset=16, search=3, strain_source="derived")
    assert direct["strain"]["exx"].shape == ref.shape
    assert not np.allclose(direct["strain"]["exx"], derived["strain"]["exx"])


def test_process_frame_direct_strain_raises_for_non_strain_model():
    model = _tiny_model()
    ref, cur = _tiny_images()
    try:
        process_frame(model, "cpu", ref, cur, step=16, subset=16, search=3, strain_source="direct")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_process_frame_rejects_unknown_strain_source():
    model = DisplacementNet(base_channels=4, max_disp_px=5.0, predict_strain=True)
    ref, cur = _tiny_images()
    try:
        process_frame(model, "cpu", ref, cur, step=16, subset=16, search=3, strain_source="bogus")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_process_frame_includes_physical_units_when_pixel_size_given():
    model = _tiny_model()
    ref, cur = _tiny_images()

    result = process_frame(
        model, "cpu", ref, cur,
        step=16, subset=16, search=3, pixel_size=0.05,
    )

    assert "u_um" in result and "v_um" in result
    assert np.allclose(result["u_um"], result["u"] * 0.05)


def test_process_frame_runtime_covers_full_frame_not_just_forward_pass(monkeypatch):
    # runtime_ms is the "computation time per image" the task brief asks the
    # pipeline to report; it must cover everything process_frame does per
    # frame (confidence/fallback included), not just the CNN forward pass --
    # otherwise the number understates the pipeline's real per-frame cost.
    # A monkeypatched, artificially slow confidence step makes this
    # deterministic: if runtime_ms doesn't include it, this assertion fails
    # regardless of how fast the forward pass itself happens to run.
    import time as time_module

    import aidic.pipeline as pipeline_module

    _real_confidence = pipeline_module.cnn_classical_confidence

    def _slow_confidence(*args, **kwargs):
        time_module.sleep(0.05)
        return _real_confidence(*args, **kwargs)

    monkeypatch.setattr(pipeline_module, "cnn_classical_confidence", _slow_confidence)

    model = _tiny_model()
    ref, cur = _tiny_images(size=96)

    result = process_frame(model, "cpu", ref, cur, step=16, subset=16, search=3)

    assert result["runtime_ms"] >= 50.0


def test_process_frame_omits_physical_units_when_pixel_size_none():
    model = _tiny_model()
    ref, cur = _tiny_images()

    result = process_frame(model, "cpu", ref, cur, step=16, subset=16, search=3)

    assert "u_um" not in result and "v_um" not in result


def test_run_live_pipeline_processes_each_current_image_in_order():
    model = _tiny_model()
    ref, _ = _tiny_images()
    current_images = [_tiny_images(seed=i)[1] for i in range(3)]
    seen_frame_indices = []

    def on_frame(result):
        seen_frame_indices.append(result["frame_index"])

    results = run_live_pipeline(
        model, "cpu", ref, current_images,
        step=16, subset=16, search=3, on_frame=on_frame,
    )

    assert len(results) == 3
    assert [r["frame_index"] for r in results] == [0, 1, 2]
    assert seen_frame_indices == [0, 1, 2]


def test_process_frame_preserves_dense_estimates_when_sparse_point_is_unmeasured(monkeypatch):
    import aidic.pipeline as pipeline_module

    def no_classical_support(*args, **kwargs):
        return {
            "points": np.array([[0, 0]]),
            "confidence": np.array([0.0]),
            "classical_confidence": np.array([0.0]),
            "classical_u": np.array([99.0]),
            "classical_v": np.array([99.0]),
            "cnn_u_at_points": np.array([99.0]),
            "cnn_v_at_points": np.array([99.0]),
        }

    monkeypatch.setattr(pipeline_module, "cnn_classical_confidence", no_classical_support)
    ref, cur = _tiny_images()
    result = process_frame(_tiny_model(), "cpu", ref, cur, step=16, subset=16, search=3)
    fb = result["confidence_grid"]
    assert not fb["valid_mask"].any() and not fb["fallback_mask"].any()
    assert np.isnan(fb["u"]).all()
    assert np.isfinite(result["u"]).all() and np.isfinite(result["strain"]["exx"]).all()


def test_process_frame_strain_smoothing_reduces_strain_noise_but_not_displacement():
    model = _tiny_model()
    ref, cur = _tiny_images(size=128)
    raw = process_frame(model, "cpu", ref, cur, step=16, subset=16, search=3)
    smooth = process_frame(model, "cpu", ref, cur, step=16, subset=16, search=3, strain_smoothing_px=6.0)
    # displacement itself is reported unsmoothed
    assert np.array_equal(raw["u"], smooth["u"]) and np.array_equal(raw["v"], smooth["v"])
    assert smooth["strain"]["exx"].std() < raw["strain"]["exx"].std()
    assert smooth["von_mises"].mean() < raw["von_mises"].mean()


def test_run_live_pipeline_forwards_strain_smoothing(monkeypatch):
    import aidic.pipeline as pipeline_mod
    seen = []
    orig = pipeline_mod.displacement_to_strain

    def spy(u, v, *args, **kwargs):
        seen.append(kwargs.get("smoothing_px"))
        return orig(u, v, *args, **kwargs)

    monkeypatch.setattr(pipeline_mod, "displacement_to_strain", spy)
    ref, cur = _tiny_images()
    run_live_pipeline(_tiny_model(), "cpu", ref, [cur], step=16, subset=16, search=3, strain_smoothing_px=4.0)
    assert seen == [4.0]
