# Quick Start

This gets you from a fresh clone to running AI-DIC on the provided sample images, and then to running it on your own image pairs. See the main [`README.md`](README.md) for the full design writeup and known limitations — this doc is just the "get it running" path.

## 1. Setup

Requires Python 3.11+. Works on Linux and macOS. Run these from the repo root:

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

**Linux with an NVIDIA GPU:** the default `torch` wheel from PyPI is built for the newest CUDA release and may be too new for your GPU driver (`torch.cuda.is_available()` returns `False` with a "driver too old" warning). Check the highest CUDA version your driver supports with `nvidia-smi` (top-right corner), then install the matching build, e.g. for CUDA 12.6:

```bash
pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu126
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # should print True
```

The device is picked automatically wherever it matters (`aidic.device.default_device()`: NVIDIA GPU `cuda` > Apple Silicon `mps` > `cpu`); pass `device=...` explicitly to override it.

`requirements.txt` pins the tested direct dependencies (`pip install -r requirements.txt`, from the repo root); it deliberately leaves `torch` unpinned so you can install the build for your hardware as above.

Windows (PowerShell):

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
# Only if you have an NVIDIA GPU: install a CUDA build of PyTorch first.
# Get the exact command for your CUDA version from https://pytorch.org/get-started/locally/
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -e .
```

The code picks hardware automatically: `device="auto"` (the default everywhere) uses an NVIDIA GPU if present, then an Apple Silicon GPU, then the CPU. Pass `device="cpu"`, `"cuda"` or `"mps"` to choose yourself, or set the environment variable `AIDIC_DEVICE=cpu` to override without editing code. If you ask for a backend that isn't available, you get a warning and the best available one is used. To see what will be used:

```bash
python -c "from aidic.device import describe_device; print(describe_device())"
```

## 2. Verify the install

```bash
pytest -q
```

You should see all tests passing. If `import aidic` fails with `ModuleNotFoundError` even though `pip show aidic` reports it installed, and your `.venv` lives under `~/Documents` (or another iCloud Drive-synced folder): iCloud can set the macOS "hidden" file flag on files inside `.venv/lib/.../site-packages`, including the editable install's `.pth` file. Python 3.13+ silently skips any `.pth` file with that flag set (a deliberate security change in `site.py`), so the editable install's path never makes it onto `sys.path`. Fix:

```bash
chflags -R nohidden .venv
```

iCloud's sync can re-apply the flag later, so this may need rerunning. The more durable fix is keeping `.venv` outside any iCloud-synced folder. If that's not the cause, or `import aidic` fails even though the install succeeded, set `PYTHONPATH` explicitly instead of relying on the editable install:

```bash
PYTHONPATH=$(pwd)/src pytest -q            # macOS / Linux
$env:PYTHONPATH="$PWD\src"; pytest -q      # Windows PowerShell
```

## 3. Try it on the provided sample images

Run the notebooks in `notebooks/` in order (`jupyter notebook` or `jupyter nbconvert --execute`):

1. **`01_synthetic_data_demo.ipynb`** — generates and visualizes a few synthetic training pairs. No checkpoint needed.
2. **`02_train_baseline_model.ipynb`** — plots the loss curve from a training run. **Training is not required to run this or later notebooks**: `checkpoints/displacement_net.pt` and `checkpoints/training_history.json` are already committed, along with several other checkpoint variants (`_v5`, `_v6`, `_corum*`, and `displacement_strain_net.pt` — a `predict_strain=True` checkpoint that outputs strain directly). Run `python scripts/run_training.py` from the repo root only if you want to retrain from scratch (auto-detects GPU/CPU; `--device`, `--epochs`, `--num-workers` control it).
3. **`03_benchmark_and_demo.ipynb`** — benchmarks the classical baseline vs. the CNN on synthetic data, then runs both on the 4 provided real images; also compares direct vs. derived strain prediction using `checkpoints/displacement_strain_net.pt`.
4. **`04_live_pipeline_demo.ipynb`** — runs the live per-frame pipeline (CNN + confidence/fallback + strain) on the real images.
5. **`05_new_image_pair_demo.ipynb`** — runs both methods on a third real pair in `new_imgs/`; a useful reference if you're about to try your own images (step 5 below), since it's a worked example of the same workflow on data this project wasn't originally built around.

## 4. The fastest way to sanity-check a new image pair: no training required

Before touching the CNN at all, the classical FFT baseline works on *any* grayscale image pair immediately — useful to get a rough sense of a new pair's displacement scale, or to cross-check the CNN's output later.

```python
from aidic.io_utils import load_grayscale
from aidic.classical import correlate_grid

ref = load_grayscale("path/to/your/reference_image.tif")
cur = load_grayscale("path/to/your/current_image.tif")

# subset/search must satisfy: search < subset // 2 (see classical.py's
# docstring on aliasing). Start with a generous subset if you don't know
# the displacement scale yet, then narrow it down.
result = correlate_grid(ref, cur, step=32, subset=64, search=16)

print("mean u:", result["u"].mean(), "mean v:", result["v"].mean())
print("mean confidence:", result["confidence"].mean())
```

A low mean confidence (well below ~0.3–0.5) usually means `subset`/`search` need adjusting, or the pattern doesn't correlate well in that region (e.g. a crack, or genuinely large displacement relative to `subset`).

## 5. Running the trained CNN on your own images

### Image requirements

- Any format Pillow can open (BMP, TIFF, PNG, JPEG, ...), 8-bit or 16-bit, color or grayscale — `aidic.io_utils.load_grayscale` handles the conversion and normalizes 16-bit images by their own min/max (not a blind `convert("L")`, which clips).
- **Height and width must both be divisible by 16.** The CNN downsamples 4 times (stride 2 each), so an arbitrary image size will error out. Center-crop or resize to the nearest multiple of 16 first.

### Minimal script

```python
import numpy as np
from scipy.ndimage import zoom
from aidic.io_utils import load_grayscale
from aidic.model import load_checkpoint
from aidic.pipeline import process_frame
from aidic.viz import plot_dic_result

def center_crop(img, size):
    h, w = img.shape
    top, left = (h - size) // 2, (w - size) // 2
    return img[top:top + size, left:left + size]

def upsample_grid(field, out_shape):
    # confidence_grid's arrays are one value per classical correlation grid
    # point (sparse), not one per pixel -- this stretches them to the
    # image's full resolution purely for visualization.
    zy, zx = out_shape[0] / field.shape[0], out_shape[1] / field.shape[1]
    return zoom(field, (zy, zx), order=1)

ref = center_crop(load_grayscale("path/to/reference.tif"), 512)  # 512 is divisible by 16
cur = center_crop(load_grayscale("path/to/current.tif"), 512)

model = load_checkpoint("checkpoints/displacement_net.pt", device="auto")  # GPU if available, else CPU
model.eval()

result = process_frame(model, "auto", ref, cur, step=32, subset=64, search=16)

print(f"mean u: {result['u'].mean():.2f} px, mean v: {result['v'].mean():.2f} px")
print(f"runtime: {result['runtime_ms']:.1f} ms")

fb = result["confidence_grid"]  # sparse: one value per grid point, see note below
n_rows = len(np.unique(fb["points"][:, 1]))
n_cols = len(np.unique(fb["points"][:, 0]))
confidence_dense = upsample_grid(fb["confidence"].reshape((n_rows, n_cols)), ref.shape)

fig = plot_dic_result(
    ref, cur, result["u"], result["v"], result["strain"],
    confidence_dense,
    runtime_ms=result["runtime_ms"],
)
fig.savefig("my_result.png", dpi=100, bbox_inches="tight")
```

To process a whole sequence of images instead of one pair, use `aidic.pipeline.run_live_pipeline(model, device, reference_image, [cur1, cur2, ...], on_frame=my_callback)` — see `notebooks/04_live_pipeline_demo.ipynb` for a worked example with plotting wired into the callback.

### If you know the physical pixel size (µm/pixel)

Pass `pixel_size=<your value>` to `process_frame` (and to `plot_dic_result`) to get displacement reported in µm alongside pixels. `aidic.calibration.pixel_size_for()` only recognizes the SEM filename convention used in this repo's own sample data — for your own images, just pass the value directly rather than relying on that function.

### If your material's displacement is much larger or smaller than ~30 pixels

The shipped checkpoint was trained with `max_disp_px=30` — its output head (`max_disp_px * tanh(...)`) is architecturally incapable of predicting displacement outside roughly that range, so it will saturate (flatten out at ±30px) if your real displacement is much bigger, or be needlessly imprecise if it's much smaller. Get a ballpark first with the classical baseline (step 4 above), then retrain:

```python
from aidic.train import train

train(
    reference_paths=["path/to/your/reference1.tif", "path/to/your/reference2.tif"],
    epochs=15,
    device="auto",  # or "cuda" / "mps" / "cpu"
    num_workers=8,  # parallel synthetic-data generation; 0 = single process
    checkpoint_path="checkpoints/my_model.pt",
    max_disp_px=<your estimated max displacement in pixels>,
    length_scale_px=<roughly 2-3x your expected speckle/feature size>,
)
```

Training time scales with `epochs × dataset_length × patch_size²`; see `scripts/run_training.py` for the exact settings this repo's checkpoint was trained with, and the README's **Results** section for timing.

## 6. Before trusting the output on a new material

Read the README's **Known limitations** section, in particular:

- Finding 1–2: the CNN can only be trusted within the displacement range it was trained for, and real displacement should be independently estimated (step 4 above) before training/evaluating.
- Finding 6: the confidence/fallback mechanism's default threshold was tuned against well-conditioned synthetic noise speckle and may not transfer to a different material's texture — check the confidence distribution (`result["confidence_grid"]["confidence"].min()/.mean()/.max()`) rather than assuming the default `confidence_threshold=0.5` is meaningful for your images.
- Finding 4: strain is derived by raw finite differences, so any hard edge in the image not seen during training (fiducial marks, scratches) can produce a locally noisy strain spike that isn't real material strain.
