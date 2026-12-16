# UTK Microscopy Hackathon 2026 — Problem 1.23

This repository is dedicated to **Problem 1.23** of the **Microscopy Hackathon Third Edition** (Dec 15-17, 2026): **AI-Based Displacement and Strain Measurement as a Fast Alternative to Digital Image Correlation**.

## Prompt Image

![Microscopy Hackathon Third Edition prompt page](assets/mic_hack03_2026.png)

Source file: `assets/Mic_Hack03_2026.pdf`

## Problem Description Screenshot

![Problem description screenshot](<assets/Screenshot 2026-12-15 at 6.56.56 PM.png>)

## Full Task Description

Read the complete problem statement here: [AI_DIC/Task_Description_AI_DIC.pdf](AI_DIC/Task_Description_AI_DIC.pdf).

## Problem

Classical Digital Image Correlation (DIC) computes sub-pixel displacement and strain fields between a reference and a loaded microscope image, but its per-point iterative optimization is too slow to run *during* a mechanical test. This project builds a faster alternative: given a reference image `I0` and a current image `I1`, estimate the dense displacement fields `u(x,y)`, `v(x,y)` and the strain fields `εxx, εyy, εxy` quickly enough to keep up with an in-progress test.

The trackable "speckle" pattern in the provided sample images is the material's own natural slip-line/microstructure texture (not an artificial dot pattern), imaged at two different modalities/magnifications: light microscopy (`AI_DIC/Referenz 2500 oben.bmp` / `AI_DIC/Test 78k oben2500.bmp`) and SEM (`AI_DIC/Referenz oben.tif` / `AI_DIC/Test 1634N oben.tif`, with a legible "10 µm" scale bar used for physical calibration).

## Approach

Two methods, built and benchmarked side by side:

1. **Classical FFT phase-correlation baseline** (`src/aidic/classical.py`) — a grid of independent per-point FFT cross-correlations (each patch's correlation is itself a vectorized FFT, but points are not batched together), with sub-pixel peak refinement. This is the speed/accuracy yardstick, and its per-point confidence also serves as a fallback signal for critical regions (cracks, pattern loss), as the task brief asks for. Because FFT phase correlation can only resolve displacement within `±subset/2` before it wraps around (aliases), `correlate_grid` rejects any `search` configuration that doesn't leave a safe margin under that bound, and flags any individual measurement that reaches the search window's edge as zero-confidence rather than reporting a plausible-looking wrong answer.
2. **Learned displacement-regression CNN** (`src/aidic/model.py`) — a compact U-Net-style encoder-decoder, trained entirely on synthetic data (`src/aidic/synth.py` warps real crops of the reference images with known displacement fields, including occasional shear bands and crack-like discontinuities, plus noise/blur/brightness augmentation). This is the actual "ML/AI method" the challenge asks for; the classical baseline exists to prove it's both correct and competitive on speed. The final layer is bounded (`max_disp_px * tanh(raw_output)`), so the model is structurally incapable of extrapolating outside a physically plausible displacement range regardless of how unfamiliar the input looks (see **Known limitations**, finding 1).

Strain fields are derived from the predicted displacement field by finite differences (`src/aidic/strain.py`), not predicted directly, since that is simpler and keeps the strain physically consistent with whichever displacement field produced it. Strain is dimensionless and scale-invariant, so it is computed directly from `u`, `v` in pixel units without rescaling by any physical calibration factor.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
pytest -q   # 47 tests, all unit-level (strain math, synthetic data, classical baseline, dataset, model, training smoke test, benchmark harness)
```

Requires PyTorch. Training defaults to `device="mps"` (Apple Silicon GPU) in `scripts/run_training.py`; there is no automatic fallback, so pass `device="cpu"` explicitly to `aidic.train.train()` on hardware without MPS. If `import aidic` fails after a fresh shell despite `pip install -e .` having succeeded, re-run `pip install -e .` or pass an explicit `PYTHONPATH=<absolute path to src>` — the editable install's `.pth` file has been observed to intermittently stop being processed between separate shell invocations in sandboxed environments; this is an environment quirk, not a project bug.

## Reproducing

Run the notebooks in `notebooks/` in order:

1. **`01_synthetic_data_demo.ipynb`** — generates and visualizes a few synthetic `(I0, I1, ground-truth u, v)` training pairs.
2. **`02_train_baseline_model.ipynb`** — trains the CNN on synthetic data and saves `checkpoints/displacement_net.pt`.
3. **`03_benchmark_and_demo.ipynb`** — benchmarks the classical baseline vs. the trained CNN on a synthetic validation set (accuracy + speed), then runs both methods on the 4 real sample images and visualizes displacement, strain, and confidence.

Benchmark numbers and the real-pair visualizations are produced live in notebook 03's output cells (not pre-baked into this repo); `checkpoints/training_history.json` records the training run's loss curve and wall-clock time. The validation set in step 3 uses a different random seed than training but draws from the same 2 reference images, so it checks generalization to unseen crops/warps, not to unseen specimens.

## Results

The checkpoint in this repo was trained for 15 epochs (4000 synthetic patches/epoch, 256×256, batch size 16) on an Apple M2 Max GPU (`device="mps"`), taking **118.5 minutes**. Training loss dropped from 9.55 to 3.12 (see **Known limitations**, finding 5, for why this run is slower per epoch than earlier attempts).

On a synthetic validation set (50 samples, different seed than training, same displacement range — up to 30px):

| Method                           | End-point error (px) | Time per image (ms) |
|----------------------------------|-----------------------|----------------------|
| Classical FFT phase-correlation  | 18.53                 | 1.6                  |
| Learned CNN                      | 5.13                  | 23.4                 |

The learned model is ~3.6x more accurate than the classical baseline at this displacement scale, at roughly 15x the per-image latency — both are well within "fast enough to run during a test" (tens of milliseconds, vs. classical DIC's typical per-point iterative optimization). See **Known limitations** below for why the classical baseline's number looks worse than it would at smaller displacement scales.

On the real image pairs: the trained CNN produces displacement fields with means close to independently-measured ground truth on the SEM pair (see **Known limitations**, finding 2, for how that ground truth was actually measured) and correspondingly sane strain fields — see notebook 03's demo plots.

## Repository Contents

- `AI_DIC/` — reference/test microscopy images and the AI-DIC task description (the only provided challenge materials)
- `assets/` — hackathon prompt image/PDF and problem-description screenshot
- `src/aidic/` — the package: image I/O, strain/metric math, synthetic data generator, classical baseline, torch dataset, CNN model, training loop, calibration, visualization, benchmark harness
- `tests/` — unit tests for every module above
- `notebooks/` — the three notebooks described above
- `docs/` — the design doc and implementation plan this work was built from

## Known limitations / what's next

This is a working baseline, not a finished, competition-grade solution. Five real, debugged findings from getting the CNN working on the *real* image pairs (not just synthetic validation data) are worth calling out explicitly, since they shape what "known limitation" means here:

1. **The CNN's output must be calibrated to the real displacement scale, and bounded.** The library's original default synthetic-training displacement range (±6px) was far smaller than the real test images' actual displacement. Training on the wrong scale alone wasn't the full story: `DisplacementNet`'s final layer originally had no output bound at all, so even after retraining at a larger scale, it still extrapolated to hundreds-to-thousands of pixels on real (out-of-distribution) image pairs — a sign of real sim-to-real generalization failure, not just a magnitude mismatch. The fix was architectural: the final layer is now `max_disp_px * tanh(raw_output)`, a standard bounded-output pattern for dense displacement/optical-flow regression, so the model is structurally incapable of extrapolating outside a physically plausible range no matter how unfamiliar the input looks. `train()` takes `max_disp_px`/`length_scale_px` and forwards the same bound to both the synthetic dataset and the model constructor, so they can't drift out of sync — but a user training on a new material/magnification would still need to pick an appropriate `max_disp_px` for their own setup (e.g. from a quick classical-baseline pass, done carefully — see finding 2), it is not auto-detected.
2. **The real images' true displacement scale is smaller than earlier measurements suggested, and the two real pairs behave very differently.** An early classical-baseline pass at a 64px correlation subset suggested displacement up to ~30px; re-measuring with larger subsets (192px, 256px, 512px) to rule out the aliasing described above shows the **SEM pair** (`AI_DIC/Referenz oben.tif` → `AI_DIC/Test 1634N oben.tif`) is actually a near-rigid translation of roughly **u≈+14px, v≈−11px**, consistent across every subset size tested. The **light-microscopy pair** (`AI_DIC/Referenz 2500 oben.bmp` → `AI_DIC/Test 78k oben2500.bmp`) is a different story: classical correlation confidence is near-zero almost everywhere at every subset size (fewer than 3 of ~2700 grid points pass a 0.1 confidence threshold at a 64px subset, zero at larger subsets) — most plausibly because the crack visible in that pair decorrelates the local texture itself rather than just displacing it, which classical cross-correlation cannot track through. `max_disp_px=30` for training is still a reasonable choice (it comfortably covers the true ~18px-magnitude SEM displacement with headroom), but on the light-microscopy pair specifically, the CNN's output should be read as an unverified dense estimate rather than a validated measurement, since there is no reliable classical reference to check it against.
3. **Classical FFT phase-correlation has a real accuracy ceiling as displacement approaches the correlation subset size**, especially on this material's periodic, self-similar slip-line texture — its 18.5px EPE above, at a subset sized from `max_disp_px`, is a genuine limitation of naive single-pass FFT correlation (no coarse-to-fine/pyramid search), not a bug. A production classical-DIC comparison would use a multi-pass or larger-subset strategy; that's future work, out of scope for this baseline.
4. **Raw (unsmoothed) finite-difference strain is sensitive to single-pixel noise at out-of-distribution hard edges.** The real images contain a solid black "X" fiducial marker that the synthetic generator never produces; the CNN's prediction right at that marker's edge is locally noisy, and `np.gradient`-based strain amplifies that into a few highly localized strain spikes in an otherwise clean field. Smoothing the displacement field before differentiating (or masking known fiducials) would remove this; not done here to keep the strain derivation simple and transparent.
5. **The synthetic data generator originally leaked a labeling artifact near patch borders.** `src/aidic/synth.py`'s `warp_image` uses `scipy.ndimage.map_coordinates` with `mode="reflect"` for any pixel whose source location falls outside the patch; a code review measured this mirrored-in fake content affecting up to ~21% of pixels per sample at this patch size/displacement range, paired with a displacement label that doesn't describe it. Fixed in `src/aidic/dataset.py` by cropping a margin beyond `max_disp_px` before warping and center-cropping back to `patch_size` afterward, so every pixel in the final training patch is provably sampled from real image content. This does cost more: the padded crop is ~1.68x the pixel count for the per-sample warp/Gaussian-filter step, so this run took 118.5 minutes vs. an earlier pre-fix run's 73.5 minutes for the same epoch/batch count — a real tradeoff of training on cleaner labels, not a regression (the fixed run also reached a lower training loss and a lower synthetic-validation EPE than the earlier one).

Beyond those five:

- No incremental/accumulated tracking across long image sequences yet (only single reference-vs-current pairs; the task's "previous result as initial guess" / large-deformation accumulation mode is not implemented).
- No dedicated crack segmentation — the confidence map may dip near high-residual regions (which includes cracks), but there is no explicit discontinuity-aware model.
- No derived-strain-error benchmark metric: the benchmark table above reports displacement end-point error only, not a separate strain-field accuracy number, even though the task brief frames strain as a primary output. Out of scope for this baseline given the deadline; strain error could be added the same way as the displacement EPE, once ground-truth strain is derived from the synthetic `u`,`v` fields the same way the predicted strain is.
- The real-pair demo in notebook 03 runs on a single 512×512 center crop of each real image, not the full image via tiling. The model's receptive field and the benchmark are both validated at 256×256 patches; full-image tiling would need to handle patch-boundary stitching, which isn't implemented here.
- A learned cost-volume / RAFT-or-PWC-Net-style optical-flow network would likely improve accuracy further; this baseline uses a simpler direct-regression CNN to get a complete, working pipeline built first.
- No live microscope/testing-machine hardware integration — the pipeline runs on static image pairs and reports per-image runtime, which stands in for "fast enough to keep up with a running test."

## Submission note

The ~2-minute video and 1-2 page project summary required for submission are produced separately and are not part of this repository.
