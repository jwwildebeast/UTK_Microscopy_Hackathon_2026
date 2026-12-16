import argparse
import json
import os
import time
from pathlib import Path

from aidic.device import default_device
from aidic.synth import SynthConfig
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
    parser.add_argument("--synth", choices=["v4", "v5"], default="v4",
                        help="synthetic-data generator: v4 (shipped checkpoint) or v5 (+ rigid shifts, "
                             "uniform stretch/shear/rotation, random load level, more cracks)")
    parser.add_argument("--extra-reference", action="append", default=[], metavar="IMAGE",
                        help="additional reference image(s) to synthesize training data from (repeatable)")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--name", default="displacement_net",
                        help="checkpoint name: writes checkpoints/<name>.pt and checkpoints/<name>_history.json "
                             "(default name keeps the original file names)")
    args = parser.parse_args()
    device = args.device or default_device()
    print(f"training on device={device} with num_workers={args.num_workers}", flush=True)

    refs = [str(p) for p in REFS] + [str(Path(p).resolve()) for p in args.extra_reference]
    synth_config = SynthConfig.v5() if args.synth == "v5" else None
    ckpt = CHECKPOINT_DIR / f"{args.name}.pt"
    history_path = CHECKPOINT_DIR / ("training_history.json" if args.name == "displacement_net"
                                     else f"{args.name}_history.json")
    print(f"synth={args.synth} epochs={args.epochs} refs={refs} -> {ckpt}", flush=True)

    start = time.time()
    history = train(
        reference_paths=refs,
        epochs=args.epochs,
        batch_size=16,
        patch_size=256,
        dataset_length=4000,
        device=device,
        checkpoint_path=str(ckpt),
        max_disp_px=30.0,
        length_scale_px=80.0,
        num_workers=args.num_workers,
        synth_config=synth_config,
    )
    elapsed_s = time.time() - start
    result = {"loss": history["loss"], "elapsed_s": elapsed_s, "device": device,
              "synth": args.synth, "epochs": args.epochs, "references": refs}
    with open(history_path, "w") as f:
        json.dump(result, f, indent=2)
    print("DONE", json.dumps(result))
