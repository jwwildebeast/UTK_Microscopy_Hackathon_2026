import torch
from aidic.model import DisplacementNet
from aidic.benchmark import run_benchmark

REFS = ["AI_DIC/Referenz 2500 oben.bmp", "AI_DIC/Referenz oben.tif"]

def test_run_benchmark_returns_expected_shape():
    model = DisplacementNet(base_channels=8)
    result = run_benchmark(model, REFS, n_samples=4, patch_size=64, device="cpu")
    for method in ("classical", "learned"):
        assert method in result
        assert result[method]["epe_px"] >= 0.0
        assert result[method]["ms_per_image"] > 0.0

def test_run_benchmark_forwards_displacement_params_to_dataset(monkeypatch):
    captured = {}
    import aidic.benchmark as benchmark_mod
    orig_dataset = benchmark_mod.SyntheticDICDataset

    class SpyDataset(orig_dataset):
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(benchmark_mod, "SyntheticDICDataset", SpyDataset)
    model = DisplacementNet(base_channels=8)
    run_benchmark(
        model, REFS, n_samples=4, patch_size=256, device="cpu",
        max_disp_px=30.0, length_scale_px=80.0,
    )
    assert captured["max_disp_px"] == 30.0
    assert captured["length_scale_px"] == 80.0

def test_run_benchmark_reports_strain_error_for_strain_model():
    model = DisplacementNet(base_channels=8, predict_strain=True)
    result = run_benchmark(model, REFS, n_samples=4, patch_size=64, device="cpu")
    assert "strain" in result
    assert result["strain"]["direct_rmse"] >= 0.0
    assert result["strain"]["derived_rmse"] >= 0.0
    assert result["strain"]["classical_rmse"] >= 0.0

def test_run_benchmark_reports_classical_strain_for_non_strain_model_too():
    model = DisplacementNet(base_channels=8)
    result = run_benchmark(model, REFS, n_samples=4, patch_size=64, device="cpu")
    assert result["classical"]["strain_rmse"] >= 0.0

def test_run_benchmark_omits_strain_key_for_non_strain_model():
    model = DisplacementNet(base_channels=8)
    result = run_benchmark(model, REFS, n_samples=4, patch_size=64, device="cpu")
    assert "strain" not in result

def test_run_benchmark_scales_classical_search_with_max_disp_px(monkeypatch):
    captured = {}
    import aidic.benchmark as benchmark_mod
    orig_correlate_grid = benchmark_mod.correlate_grid

    def spy_correlate_grid(*args, **kwargs):
        captured.update(kwargs)
        return orig_correlate_grid(*args, **kwargs)

    monkeypatch.setattr(benchmark_mod, "correlate_grid", spy_correlate_grid)
    model = DisplacementNet(base_channels=8)
    run_benchmark(
        model, REFS, n_samples=1, patch_size=256, device="cpu",
        max_disp_px=30.0, length_scale_px=80.0,
    )
    assert captured["search"] >= 30
