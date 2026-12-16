import json
import time

from aidic.train import train

REFS = [
    "AI_DIC/Referenz 2500 oben.bmp",
    "AI_DIC/Referenz oben.tif",
]

if __name__ == "__main__":
    start = time.time()
    history = train(
        reference_paths=REFS,
        epochs=15,
        batch_size=16,
        patch_size=256,
        dataset_length=4000,
        device="mps",
        checkpoint_path="checkpoints/displacement_net.pt",
        max_disp_px=30.0,
        length_scale_px=80.0,
    )
    elapsed_s = time.time() - start
    result = {"loss": history["loss"], "elapsed_s": elapsed_s}
    with open("checkpoints/training_history.json", "w") as f:
        json.dump(result, f, indent=2)
    print("DONE", json.dumps(result))
