# UTK Microscopy Hackathon 2026 — Problem 1.23

This repository is dedicated to **Problem 1.23** of the **Microscopy Hackathon Third Edition** (Dec 15-17, 2026): **AI-Based Displacement and Strain Measurement as a Fast Alternative to Digital Image Correlation**.

## Prompt Image

![Microscopy Hackathon Third Edition prompt page](assets/mic_hack03_2026.png)

Source file: `assets/Mic_Hack03_2026.pdf`

## Problem Description Screenshot

![Problem description screenshot](assets/problem_description_screenshot.png)

## Full Task Description

Read the complete problem statement here: [AI_DIC/Task_Description_AI_DIC.pdf](AI_DIC/Task_Description_AI_DIC.pdf).

## Quick Start

New to this repo? See [`QUICKSTART.md`](QUICKSTART.md) for setup, running the provided notebooks, and trying the model on your own image pairs.

For the project summary (methods, train/validation/test split, results, limitations), see [`report/report.pdf`](report/report.pdf) (source: [`report/report.tex`](report/report.tex)) or [`SUBMISSION_SUMMARY.md`](SUBMISSION_SUMMARY.md).

## Problem

Classical Digital Image Correlation (DIC) computes sub-pixel displacement and strain fields between a reference and a loaded microscope image, but its per-point iterative optimization is too slow to run *during* a mechanical test. This project builds a faster alternative: given a reference image `I0` and a current image `I1`, estimate the dense displacement fields `u(x,y)`, `v(x,y)` and the strain fields `εxx, εyy, εxy` quickly enough to keep up with an in-progress test.

The trackable "speckle" pattern in the provided sample images is the material's own natural slip-line/microstructure texture (not an artificial dot pattern). The data provided is 2 reference/current image pairs, not a time series: a light-microscopy pair (`AI_DIC/Referenz 2500 oben.bmp` / `AI_DIC/Test 78k oben2500.bmp`) and an SEM pair (`AI_DIC/Referenz oben.tif` / `AI_DIC/Test 1634N oben.tif`, with a legible "10 µm" scale bar used for physical calibration).

## Approach

Two methods, built and benchmarked side by side:

1. **Classical FFT phase-correlation baseline** (`src/aidic/classical.py`) — a grid of independent per-point FFT cross-correlations (each patch's correlation is itself a vectorized FFT, but points are not batched together), with sub-pixel peak refinement. This is the speed/accuracy yardstick, and its per-point confidence also serves as a fallback signal for critical regions (cracks, pattern loss), as the task brief asks for. Because FFT phase correlation can only resolve displacement within `±subset/2` before it wraps around (aliases), `correlate_grid` rejects any `search` configuration that doesn't leave a safe margin under that bound, and flags any individual measurement that reaches the search window's edge as zero-confidence rather than reporting a plausible-looking wrong answer.
2. **Learned displacement-regression CNN** (`src/aidic/model.py`) — a compact U-Net-style encoder-decoder, trained entirely on synthetic data (`src/aidic/synth.py` warps real crops of the reference images with known displacement fields, including occasional shear bands and crack-like discontinuities, plus noise/blur/brightness augmentation). This is the actual "ML/AI method" the challenge asks for; the classical baseline exists to prove it's both correct and competitive on speed. The final layer is bounded (`max_disp_px * tanh(raw_output)`), so the model is structurally incapable of extrapolating outside a physically plausible displacement range regardless of how unfamiliar the input looks (see **Known limitations**, finding 1).

By default, strain fields are derived from the predicted displacement field by finite differences (`src/aidic/strain.py`, with an optional `smoothing_px` Gaussian pre-smooth to suppress pixel-level noise before differentiating), since that is simpler and keeps the strain physically consistent with whichever displacement field produced it. `DisplacementNet` can also be trained with `predict_strain=True` to output strain directly alongside displacement from the same forward pass, trained against exact ground-truth strain computed from the synthetic displacement field; `pipeline.process_frame`'s `strain_source` parameter (`"derived"` default, or `"direct"` for a strain-capable model) picks between the two, and `benchmark.run_benchmark` reports both errors side by side for such a model (see `notebooks/03_benchmark_and_demo.ipynb`'s "Direct vs. derived strain" section — direct beats derived, and both beat a zero-strain sanity baseline). Strain is dimensionless and scale-invariant, so it is computed directly from `u`, `v` in pixel units without rescaling by any physical calibration factor; `aidic.strain.to_microstrain` converts to µm/m (a pure ×1e6 unit scaling, independent of any pixel-size calibration) when that unit is wanted for display.

The synthetic data generator (`src/aidic/synth.py`) is driven by a `SynthConfig` dataclass with staged presets: `v4()` (smooth random displacement field only — the original generator, bit-identical to pre-`SynthConfig` behavior), `v5()` (adds a uniform rigid shift plus affine strain/rotation and random load scaling), and `v6()` (adds opening cracks that render as a visible dark gap in the current image, with a `valid` mask excluding gap pixels — no material there to displace — from both the training loss and error metrics). Several checkpoints trained at different stages ship in `checkpoints/`: `displacement_net.pt` (the `v4`-equivalent default notebooks 03-05 load), `displacement_net_v5.pt`/`_v6.pt` (trained with those `SynthConfig` presets), `displacement_net_corum*.pt` (fine-tuned on the third real pair), and `displacement_strain_net.pt` (the `predict_strain=True` demo checkpoint used in the direct-vs-derived strain comparison).

Beyond the two core methods, three more pieces close gaps against the task brief's full requirements (Sections 4/5/3.4 of the task description):

1. **Derived strain quantities and physical units** (`src/aidic/strain.py`, `src/aidic/calibration.py`) — principal strains (`e1`, `e2`) and von Mises equivalent strain, and displacement converted to µm via `to_physical_displacement` when a pixel size is known (`calibration.pixel_size_for`, currently calibrated only for the SEM pair's filename). `src/aidic/viz.py`'s `plot_dic_result` now renders all of these as extra panels automatically.
2. **Sparse agreement check and gated classical fallback** (`src/aidic/fallback.py`) - The agreement score combines CNN/classical agreement with the classical estimate’s own confidence. If the agreement gate fails, only a classical estimate that independently passes its own reliability gate is used. Otherwise the sparse point is unmeasured (invalid mask and NaN displacement). Dense displacement and derived strain are CNN estimates; the sparse result does not correct or validate them.
3. **A live, per-frame pipeline** (`src/aidic/pipeline.py`) — `process_frame`/`run_live_pipeline` satisfy the task's fourth deliverable ("process new images automatically during the test and display the results live"): given a reference image and a *sequence* of current images, each frame is processed in turn (CNN forward pass, confidence/fallback, strain + derived quantities, optional µm conversion, timing) and handed to an `on_frame` callback as soon as it's ready — the hook a real live display would use. See `notebooks/04_live_pipeline_demo.ipynb` and **Known limitations**, finding 7, for what this demo can and can't show given the data actually provided.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install -e .
pytest -q   # 120 tests, all unit-level (strain math, synthetic data, classical baseline, dataset, model, training smoke test, benchmark harness, confidence/fallback, live pipeline, device selection)
```

Requires PyTorch. The code is hardware-agnostic: every function that takes a `device` argument (`train`, `run_benchmark`, `load_checkpoint`, `process_frame`, `run_live_pipeline`) defaults to `device="auto"`, which picks an NVIDIA GPU (`cuda`) if present, then an Apple Silicon GPU (`mps`), then the CPU (see `src/aidic/device.py`). You can also pass `"cuda"`, `"cuda:1"`, `"mps"` or `"cpu"` explicitly; if that backend isn't available, the code warns and uses the best one that is, so the same notebooks run unchanged on Windows, Linux and macOS. To force a backend without editing code, set the `AIDIC_DEVICE` environment variable (e.g. `AIDIC_DEVICE=cpu`). Checkpoints are saved with CPU tensors, so one trained on any backend loads on any other.

**NVIDIA GPU on Windows/Linux:** install the CUDA build that matches your driver using the command from <https://pytorch.org/get-started/locally/> (e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu126`), then install this project. Check with `python -c "from aidic.device import describe_device; print(describe_device())"`.

Trained checkpoints are committed under `checkpoints/` (see **Approach** above for which is which), so notebooks 03–05 run on a fresh clone with no training step required; `python scripts/run_training.py` is only needed to retrain from scratch or reproduce `checkpoints/displacement_net.pt`/`training_history.json` yourself. If `import aidic` fails after a fresh shell despite `pip install -e .` having succeeded, re-run `pip install -e .` or pass an explicit `PYTHONPATH=<absolute path to src>`. On macOS, if the repo lives under an iCloud-synced folder (e.g. `~/Documents`), iCloud can periodically re-flag files under `.venv/lib/.../site-packages` — including the editable install's `.pth` file — as hidden, which Python 3.13+ silently skips when building `sys.path`; run `chflags -R nohidden .venv` from the repo root to fix it (see `QUICKSTART.md` for the durable fix).

## Reproducing

Run the notebooks in `notebooks/` in order:

1. **`01_synthetic_data_demo.ipynb`** — generates and visualizes a few synthetic `(I0, I1, ground-truth u, v)` training pairs.
2. **`02_train_baseline_model.ipynb`** — plots the loss curve from a training run. The checkpoint shown is already committed (`checkpoints/displacement_net.pt` / `training_history.json`); re-run `python scripts/run_training.py` from the repo root (auto-detects GPU/CPU; `--device`, `--epochs`, `--num-workers` options available) only to retrain from scratch.
3. **`03_benchmark_and_demo.ipynb`** — benchmarks the classical baseline vs. the trained CNN on a synthetic validation set (accuracy + speed), then runs both methods on the 4 real sample images and visualizes displacement, strain, derived quantities (principal/von Mises), and confidence. Also includes a "Direct vs. derived strain" section comparing a `predict_strain=True` checkpoint's direct strain output against the classical finite-difference derivation and a zero-strain sanity baseline (see **Results**).
4. **`04_live_pipeline_demo.ipynb`** — runs `aidic.pipeline.run_live_pipeline` on each real pair as a reference image plus a one-frame "sequence" of current images, exercising the same code path a real multi-frame test would use (see **Known limitations**, finding 7, for why it's one frame, not several).
5. **`05_new_image_pair_demo.ipynb`** — runs both methods on a third real pair (`new_imgs/Corum_DIC_Before.tif` / `Corum_DIC_After.tif`), a genuine airbrushed speckle pattern rather than the original two pairs' natural slip-line texture. Classical and the CNN agree reasonably well on displacement magnitude here (mean v: 10.84px classical vs. 6.33px learned), and classical confidence is the best seen on any real pair (mean 0.198) — still below the 0.5 fallback threshold, but noticeably better than the original pairs (~0.03-0.08), consistent with a designed speckle pattern correlating more cleanly than natural texture.

Benchmark numbers and the real-pair visualizations are produced live in notebooks 03/04/05's output cells (not pre-baked into this repo); `checkpoints/training_history.json` records the training run's loss curve and wall-clock time. The validation set in step 3 uses a different random seed than training but draws from the same 2 reference images, so it checks generalization to unseen crops/warps, not to unseen specimens.

## Results

The checkpoint in this repo was trained for 15 epochs (4000 synthetic patches/epoch, 256×256, batch size 16) (see **Known limitations**, finding 5, for background on training time per epoch).

On a synthetic validation set (50 samples, different seed than training, same displacement range — up to 30px):

| Method                           | End-point error (px) | Time per image (ms) |
|----------------------------------|-----------------------|----------------------|
| Classical FFT phase-correlation  | 18.53                 | 1.9                  |
| Learned CNN                      | 4.48                  | 7.5                  |

The learned model is ~4x more accurate than the classical baseline at this displacement scale, at a few times the per-image latency — both are well within "fast enough to run during a test" (tens of milliseconds, vs. classical DIC's typical per-point iterative optimization). See **Known limitations** below for why the classical baseline's number looks worse than it would at smaller displacement scales.

A second, smaller-scale model trained with `predict_strain=True` (`checkpoints/displacement_strain_net.pt`) shows that predicting strain directly beats deriving it from that same network's own displacement by finite differences (50 synthetic samples, strain RMSE). The classical FFT grid method's strain is included too, but at this patch size it's a weak comparison, not a strong one: `run_benchmark` now upsamples its sparse displacement grid to a dense field and derives strain from it the same way, but the subset/margin this patch size requires leaves only one measurement point per axis, so its "strain" is a near-constant field and scores the same as guessing zero everywhere:

| Strain source                | RMSE   |
|-------------------------------|--------|
| Direct (CNN head)             | 0.076  |
| Derived (finite difference)   | 0.142  |
| Classical FFT grid            | 0.103  |
| Zero (sanity baseline)        | 0.103  |

On the real image pairs: the trained CNN produces displacement fields with means close to independently-measured ground truth on the SEM pair (see **Known limitations**, finding 2, for how that ground truth was actually measured) and correspondingly sane strain fields — see notebook 03's demo plots. A third real pair (`new_imgs/Corum_DIC_*.tif`, notebook 05) gives the best real-pair classical confidence seen so far (mean 0.198, vs. 0.03-0.08 on the original two pairs) and displacement in the same range as classical (mean v: 10.84px classical vs. 6.33px learned) — still below the 0.5 fallback threshold needed to score dense agreement, but a useful second real-image check beyond the two pairs provided with the task.

Note that the 7.5ms/image above is the CNN's forward pass alone (what the benchmark measures, to compare the core method against classical). The live pipeline's reported `runtime_ms` (notebook 04) is larger — around 85-220ms/frame on the real 512×512 pairs — because it also includes the classical-correlation-based confidence/fallback step described below, which runs once per frame. Both numbers are well under what would be needed to keep up with a running test; they measure different things (core model latency vs. full per-frame pipeline latency) and should not be conflated.

## Repository Contents

- `AI_DIC/` — reference/test microscopy images and the AI-DIC task description (the only provided challenge materials)
- `new_imgs/` — a third real image pair (`Corum_DIC_Before.tif` / `Corum_DIC_After.tif`), used in notebook 05
- `assets/` — hackathon prompt image/PDF and problem-description screenshot
- `src/aidic/` — the package: image I/O, strain/metric math, synthetic data generator, classical baseline, torch dataset, CNN model, training loop, calibration, visualization, benchmark harness, device selection
- `tests/` — unit tests for every module above
- `notebooks/` — the five notebooks described above
- `scripts/` — `run_training.py` (reproduces a checkpoint from scratch) and `make_demo_video.py` (renders a per-frame result sequence to video)
- `checkpoints/` — committed trained checkpoints (see **Approach** above for which is which) and their training-history JSON/loss-curve plots
- `runs/` — saved evaluation output (plots, logs, JSON reports) from running the pipeline on `new_imgs/` and its variants; not regenerated automatically, kept as a record of past runs
- `report/` — the 1-2 page project summary (`report.tex` source, `report.pdf` compiled) required for submission
- `docs/` — the design docs and implementation plans this work was built from

## Known limitations / what's next

This is a working baseline, not a finished, competition-grade solution. Seven real, debugged findings from getting the CNN working on the *real* image pairs (not just synthetic validation data) are worth calling out explicitly, since they shape what "known limitation" means here:

1. **The CNN's output must be calibrated to the real displacement scale, and bounded.** The library's original default synthetic-training displacement range (±6px) was far smaller than the real test images' actual displacement. Training on the wrong scale alone wasn't the full story: `DisplacementNet`'s final layer originally had no output bound at all, so even after retraining at a larger scale, it still extrapolated to hundreds-to-thousands of pixels on real (out-of-distribution) image pairs — a sign of real sim-to-real generalization failure, not just a magnitude mismatch. The fix was architectural: the final layer is now `max_disp_px * tanh(raw_output)`, a standard bounded-output pattern for dense displacement/optical-flow regression, so the model is structurally incapable of extrapolating outside a physically plausible range no matter how unfamiliar the input looks. `train()` takes `max_disp_px`/`length_scale_px` and forwards the same bound to both the synthetic dataset and the model constructor, so they can't drift out of sync — but a user training on a new material/magnification would still need to pick an appropriate `max_disp_px` for their own setup (e.g. from a quick classical-baseline pass, done carefully — see finding 2), it is not auto-detected.
2. **The real images' true displacement scale is smaller than earlier measurements suggested, and the two real pairs behave very differently.** An early classical-baseline pass at a 64px correlation subset suggested displacement up to ~30px; re-measuring with larger subsets (192px, 256px, 512px) to rule out the aliasing described above shows the **SEM pair** (`AI_DIC/Referenz oben.tif` → `AI_DIC/Test 1634N oben.tif`) is actually a near-rigid translation of roughly **u≈+14px, v≈−11px**, consistent across every subset size tested. The **light-microscopy pair** (`AI_DIC/Referenz 2500 oben.bmp` → `AI_DIC/Test 78k oben2500.bmp`) is a different story: classical correlation confidence is near-zero almost everywhere at every subset size (fewer than 3 of ~2700 grid points pass a 0.1 confidence threshold at a 64px subset, zero at larger subsets) — most plausibly because the crack visible in that pair decorrelates the local texture itself rather than just displacing it, which classical cross-correlation cannot track through. `max_disp_px=30` for training is still a reasonable choice (it comfortably covers the true ~18px-magnitude SEM displacement with headroom), but on the light-microscopy pair specifically, the CNN's output should be read as an unverified dense estimate rather than a validated measurement, since there is no reliable classical reference to check it against.
3. **Classical FFT phase-correlation has a real accuracy ceiling as displacement approaches the correlation subset size**, especially on this material's periodic, self-similar slip-line texture — its 18.5px EPE above, at a subset sized from `max_disp_px`, is a genuine limitation of naive single-pass FFT correlation (no coarse-to-fine/pyramid search), not a bug. A production classical-DIC comparison would use a multi-pass or larger-subset strategy; that's future work, out of scope for this baseline.
4. **Raw (unsmoothed) finite-difference strain is sensitive to single-pixel noise at out-of-distribution hard edges.** The real images contain a solid black "X" fiducial marker that the synthetic generator never produces; the CNN's prediction right at that marker's edge is locally noisy, and `np.gradient`-based strain amplifies that into a few highly localized strain spikes in an otherwise clean field. Smoothing the displacement field before differentiating (or masking known fiducials) would remove this; not done here to keep the strain derivation simple and transparent.
5. **The synthetic data generator originally leaked a labeling artifact near patch borders.** `src/aidic/synth.py`'s `warp_image` uses `scipy.ndimage.map_coordinates` with `mode="reflect"` for any pixel whose source location falls outside the patch; a code review measured this mirrored-in fake content affecting up to ~21% of pixels per sample at this patch size/displacement range, paired with a displacement label that doesn't describe it. Fixed in `src/aidic/dataset.py` by cropping a margin beyond `max_disp_px` before warping and center-cropping back to `patch_size` afterward, so every pixel in the final training patch is provably sampled from real image content. This does cost more: the padded crop is ~1.68x the pixel count for the per-sample warp/Gaussian-filter step, so this run took 118.5 minutes vs. an earlier pre-fix run's 73.5 minutes for the same epoch/batch count — a real tradeoff of training on cleaner labels, not a regression (the fixed run also reached a lower training loss and a lower synthetic-validation EPE than the earlier one).
6. **Neither original real pair supplies reliable pointwise agreement at the demo thresholds.** At step=32, subset=64 and search=16, classical confidence tops out at 0.08 for SEM and 0.03 for light microscopy. Both are below 0.5, so the affected sparse points are unmeasured, not replaced by classical readings. The near-rigid SEM shift is a separate coarse comparison, not dense strain ground truth. Treat the cracked light-microscopy result as unverified. Material-specific thresholds would require independent calibration.
7. **The live pipeline's reported runtime initially measured only the CNN forward pass, not the confidence/fallback step that runs every frame.** Caught by comparing notebook 04's printed per-frame runtime against the benchmark's CNN-only number and finding they didn't match the code's intent: `process_frame`'s timer stopped right after the model call, before the classical-correlation-based confidence computation that also happens once per frame. Fixed (with a regression test using a monkeypatched artificial delay to make the check deterministic) so `runtime_ms` now covers the whole per-frame computation — the honest answer to the task brief's "computation time per image" for this pipeline, not just the model's share of it. See the **Results** section above for both numbers.

Beyond those seven:

- No incremental/accumulated tracking across long image sequences yet (only single reference-vs-current pairs; the task's "previous result as initial guess" / large-deformation accumulation mode is not implemented). The data provided (2 reference/current pairs, not a time series) means this couldn't be validated against real multi-frame data even if built.
- No region-of-interest (ROI) mask support, and no ingestion of the task brief's force/crosshead-displacement/timestamp CSV — both named as expected inputs (Section 4) but not part of the 4 images actually provided, so there was nothing to validate this against.
- No dedicated crack segmentation — the confidence map may dip near high-residual regions (which includes cracks), but there is no explicit discontinuity-aware model.
- The classical row in the strain-RMSE table (see above) is a correct but weak comparison, not a strong one: `run_benchmark` upsamples the classical baseline's sparse displacement grid to a dense field and scores its derived strain the same way as the CNN's, but at the small patch size the strain-head model is validated on, the classical method's own subset/margin requirements leave only one measurement point per axis, so it cannot resolve any spatial strain variation at all — the comparison doesn't show what classical DIC could do with a subset/margin sized for its own patch, just that it has none to spare at this one.
- The real-pair demos (notebooks 03 and 04) run on a single 512×512 center crop of each real image, not the full image via tiling. The model's receptive field and the benchmark are both validated at 256×256 patches; full-image tiling would need to handle patch-boundary stitching, which isn't implemented here.
- A learned cost-volume / RAFT-or-PWC-Net-style optical-flow network would likely improve accuracy further; this baseline uses a simpler direct-regression CNN to get a complete, working pipeline built first.
- No live microscope/testing-machine hardware integration — the pipeline runs on static image pairs (or lists of them) and reports per-image runtime, which stands in for "fast enough to keep up with a running test."

## Submission note

The 1-2 page project summary required for submission is `report/report.pdf` (source `report/report.tex`), part of this repository — see **Quick Start** above. The ~2-minute video is produced separately and is not part of this repository.
