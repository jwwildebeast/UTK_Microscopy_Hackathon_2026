"""Train the displacement CNN with the settings used for the shipped checkpoint.

Run from the repository root:

    python scripts/run_training.py
    python scripts/run_training.py --device cpu
    python scripts/run_training.py --device cuda --num-workers 4
"""

import argparse
import json
import os
import time
from pathlib import Path

from aidic.device import describe_device, get_device
from aidic.train import train

REPO_ROOT = Path(__file__).resolve().parents[1]
REFS = [
    str(REPO_ROOT / "AI_DIC" / "Referenz 2500 oben.bmp"),
    str(REPO_ROOT / "AI_DIC" / "Referenz oben.tif"),
]
CHECKPOINT_DIR = REPO_ROOT / "checkpoints"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--device", default="auto", help="auto (default), cuda, cuda:N, mps, or cpu")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dataset-length", type=int, default=4000)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="CPU worker processes for synthetic data generation (0 = main process)",
    )
    args = parser.parse_args()

    device = get_device(args.device)
    print(f"Training on: {describe_device(device)}; num_workers={args.num_workers}")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    start = time.time()
    history = train(
        reference_paths=REFS,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patch_size=256,
        dataset_length=args.dataset_length,
        device=device,
        checkpoint_path=str(CHECKPOINT_DIR / "displacement_net.pt"),
        max_disp_px=30.0,
        length_scale_px=80.0,
        num_workers=args.num_workers,
    )
    elapsed_s = time.time() - start
    result = {
        "loss": history["loss"],
        "elapsed_s": elapsed_s,
        "device": str(device),
    }
    with open(CHECKPOINT_DIR / "training_history.json", "w") as f:
        json.dump(result, f, indent=2)
    print("DONE", json.dumps(result))


if __name__ == "__main__":
    main()
