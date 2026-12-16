import argparse
import json
import os
import time
from pathlib import Path

from aidic.device import default_device
from aidic.train import train

REPO_ROOT = Path(__file__).resolve().parents[1]

REFS = [
    REPO_ROOT / "AI_DIC" / "Referenz 2500 oben.bmp",
    REPO_ROOT / "AI_DIC" / "Referenz oben.tif",
]
CHECKPOINT_DIR = REPO_ROOT / "checkpoints"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the v4 DisplacementNet checkpoint.")
    parser.add_argument("--device", default=None,
                        help="cuda, cuda:1, mps or cpu (default: auto-detect, cuda > mps > cpu)")
    parser.add_argument("--num-workers", type=int, default=min(8, os.cpu_count() or 1),
                        help="parallel synthetic-data worker processes (0 = generate in the main process)")
    args = parser.parse_args()
    device = args.device or default_device()
    print(f"training on device={device} with num_workers={args.num_workers}", flush=True)

    start = time.time()
    history = train(
        reference_paths=[str(p) for p in REFS],
        epochs=15,
        batch_size=16,
        patch_size=256,
        dataset_length=4000,
        device=device,
        checkpoint_path=str(CHECKPOINT_DIR / "displacement_net.pt"),
        max_disp_px=30.0,
        length_scale_px=80.0,
        num_workers=args.num_workers,
    )
    elapsed_s = time.time() - start
    result = {"loss": history["loss"], "elapsed_s": elapsed_s, "device": device}
    with open(CHECKPOINT_DIR / "training_history.json", "w") as f:
        json.dump(result, f, indent=2)
    print("DONE", json.dumps(result))
