# Same settings as scripts/run_training.py (v4 checkpoint), device switched to CUDA.
import json, time
from aidic.train import train
REFS = ["AI_DIC/Referenz 2500 oben.bmp", "AI_DIC/Referenz oben.tif"]
start = time.time()
history = train(reference_paths=REFS, epochs=15, batch_size=16, patch_size=256,
                dataset_length=4000, device="cuda",
                checkpoint_path="checkpoints/displacement_net.pt",
                max_disp_px=30.0, length_scale_px=80.0)
result = {"loss": history["loss"], "elapsed_s": time.time() - start}
json.dump(result, open("checkpoints/training_history.json", "w"), indent=2)
print("DONE", json.dumps(result))
