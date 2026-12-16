import os
from aidic.train import train

REFS = ["AI_DIC/Referenz 2500 oben.bmp", "AI_DIC/Referenz oben.tif"]

def test_train_smoke_runs_and_loss_decreases(tmp_path):
    ckpt = tmp_path / "model.pt"
    history = train(
        reference_paths=REFS, epochs=2, batch_size=4, patch_size=64,
        dataset_length=16, device="cpu", checkpoint_path=str(ckpt),
    )
    assert history["loss"][-1] < history["loss"][0]
    assert ckpt.exists()
