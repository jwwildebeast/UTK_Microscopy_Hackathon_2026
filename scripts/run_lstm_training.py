"""Train the fault-prediction LSTM on top of a trained displacement CNN.

Runs on any hardware: by default picks an NVIDIA GPU (CUDA) if present, then
an Apple Silicon GPU (MPS), then the CPU. Override with ``--device`` or the
``AIDIC_DEVICE`` environment variable.

Run from the repository root:

    python scripts/run_lstm_training.py                 # auto-detect
    python scripts/run_lstm_training.py --device cpu    # force CPU
"""

import argparse
import json
import time
from pathlib import Path

from aidic.device import describe_device, get_device
from aidic.model import load_checkpoint
from aidic.train_fault_lstm import train_fault_lstm

REPO_ROOT = Path(__file__).resolve().parent.parent
REFS = [
    str(REPO_ROOT / "AI_DIC" / "Referenz 2500 oben.bmp"),
    str(REPO_ROOT / "AI_DIC" / "Referenz oben.tif"),
]
CHECKPOINT_DIR = REPO_ROOT / "checkpoints"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="auto", help="auto (default), cuda, cuda:N, mps, or cpu")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--dataset-length", type=int, default=200)
    parser.add_argument(
        "--displacement-checkpoint", default=str(CHECKPOINT_DIR / "displacement_net.pt"),
        help="Trained DisplacementNet checkpoint used to generate per-frame strain/confidence features.",
    )
    args = parser.parse_args()

    device = get_device(args.device)
    print(f"Training on: {describe_device(device)}")

    displacement_model = load_checkpoint(args.displacement_checkpoint, device=device)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    start = time.time()
    history = train_fault_lstm(
        REFS,
        displacement_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        dataset_length=args.dataset_length,
        device=device,
        checkpoint_path=str(CHECKPOINT_DIR / "fault_lstm.pt"),
    )
    elapsed_s = time.time() - start
    result = {"loss": history["loss"], "elapsed_s": elapsed_s, "device": str(device)}
    with open(CHECKPOINT_DIR / "fault_lstm_training_history.json", "w") as f:
        json.dump(result, f, indent=2)
    print("DONE", json.dumps(result))


if __name__ == "__main__":
    main()
