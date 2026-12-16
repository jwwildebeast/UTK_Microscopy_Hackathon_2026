"""Train the displacement CNN with the settings used for the shipped checkpoint.

Run from the repository root:

    python scripts/run_training.py
    python scripts/run_training.py --device cpu
    python scripts/run_training.py --device cuda --num-workers 4
    python scripts/run_training.py --synth v5 --epochs 40 \\
        --extra-reference runs/Corum_DIC_Before_roi.png --name displacement_net_v5
"""

import argparse
import json
import os
import time
from pathlib import Path

from aidic.device import describe_device, get_device
from aidic.synth import SynthConfig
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
    parser.add_argument(
        "--synth",
        choices=["v4", "v5", "v6"],
        default="v4",
        help="synthetic-data generator: v4 (shipped checkpoint) or v5 (+ rigid shifts, "
        "uniform stretch/shear/rotation, random load level, more cracks) or v6 (v5 + opening "
        "cracks rendered as a visible gap, masked out of the loss)",
    )
    parser.add_argument(
        "--extra-reference",
        action="append",
        default=[],
        metavar="IMAGE",
        help="additional reference image(s) to synthesize training data from (repeatable)",
    )
    parser.add_argument(
        "--name",
        default="displacement_net",
        help="checkpoint name: writes checkpoints/<name>.pt and checkpoints/<name>_history.json "
        "(the default name keeps the original file names)",
    )
    args = parser.parse_args()

    device = get_device(args.device)
    refs = REFS + [str(Path(p).resolve()) for p in args.extra_reference]
    synth_config = {"v4": None, "v5": SynthConfig.v5(), "v6": SynthConfig.v6()}[args.synth]
    ckpt = CHECKPOINT_DIR / f"{args.name}.pt"
    history_path = CHECKPOINT_DIR / (
        "training_history.json" if args.name == "displacement_net" else f"{args.name}_history.json"
    )
    print(f"Training on: {describe_device(device)}; num_workers={args.num_workers}")
    print(f"synth={args.synth} epochs={args.epochs} refs={refs} -> {ckpt}", flush=True)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    start = time.time()
    history = train(
        reference_paths=refs,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patch_size=256,
        dataset_length=args.dataset_length,
        device=device,
        checkpoint_path=str(ckpt),
        max_disp_px=30.0,
        length_scale_px=80.0,
        num_workers=args.num_workers,
        synth_config=synth_config,
    )
    elapsed_s = time.time() - start
    result = {
        "loss": history["loss"],
        "elapsed_s": elapsed_s,
        "device": str(device),
        "synth": args.synth,
        "epochs": args.epochs,
        "references": refs,
    }
    with open(history_path, "w") as f:
        json.dump(result, f, indent=2)
    print("DONE", json.dumps(result))


if __name__ == "__main__":
    main()
