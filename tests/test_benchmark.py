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
