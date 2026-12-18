# v4 settings + the Corum speckle reference (border-free ROI crop), parallel data loading.
import json, time
from aidic.train import train
REFS = ["AI_DIC/Referenz 2500 oben.bmp", "AI_DIC/Referenz oben.tif", "runs/Corum_DIC_Before_roi.png"]
if __name__ == "__main__":
    start = time.time()
    history = train(reference_paths=REFS, epochs=60, batch_size=16, patch_size=256,
                    dataset_length=4000, device="cuda",
                    checkpoint_path="checkpoints/displacement_net_corum_e60.pt",
                    max_disp_px=30.0, length_scale_px=80.0, num_workers=16)
    result = {"loss": history["loss"], "elapsed_s": time.time() - start, "refs": REFS}
    json.dump(result, open("checkpoints/training_history_corum_e60.json", "w"), indent=2)
    print("DONE", json.dumps(result))
