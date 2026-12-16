# AI-DIC Baseline: Design Doc

Date: 2026-12-15
Status: draft, pending approval

## Intent and Why

Problem 1.23 ("AI-Based Displacement and Strain Measurement as a Fast
Alternative to Digital Image Correlation") asks for an ML/AI method that
estimates dense displacement fields u(x,y), v(x,y) and strain fields
εxx, εyy, εxy from a reference/current microscope image pair, fast enough
to run between frames of a running mechanical test. Classical DIC is
accurate but too slow for this.

This design covers building a **working prototype/baseline** during the
Machine Learning for Microscopy Hackathon (Dec 15-17, 2026; per the Slack
rules, submissions are due Dec 17, 2026, 11:59 PM EST). We are on day one,
with roughly the full event window available, not a few spare hours. A
real submission for this challenge needs: a ~2-minute video, a 1-2 page
project summary, and a publicly accessible code link with a README; the
video and summary are the user's to produce, but the code + README this
plan builds should be submission-ready, not just a personal prototype.
No further challenge data is expected beyond the 4 sample images already
provided. It is explicitly a baseline that should already be a credible,
demo-able submission, not a finished, competition-grade solution — there
is room to extend accuracy/robustness with remaining event time once v1
runs end-to-end.

**Priority order if time runs short:** (1) classical FFT baseline +
demo on the real pairs is the fast, cheap floor — ship this first so
there is always something working; (2) the learned CNN is the priority
deliverable, since the task explicitly asks for an ML/AI method and the
classical approach alone would not satisfy the challenge; (3) the full
benchmark harness and polished notebooks are the first things to trim if
the clock runs out, in favor of a working CNN with partial benchmarking.

## What We Have

- Task description: `AI_DIC/Task_Description_AI_DIC.pdf`.
- Four sample images, two pairs:
  - Light microscopy: `Referenz 2500 oben.bmp` / `Test 78k oben2500.bmp`
    (2048×1536, RGB, 2500x-ish magnification per filename).
  - SEM: `Referenz oben.tif` / `Test 1634N oben.tif` (3072×2304, Zeiss SEM,
    AsB detector, 1000x, per embedded metadata bar).
- No pixel-size, ROI mask, or force/time CSV accompanies these samples —
  only the raw images.
- The trackable texture is **not** an artificial speckle dot pattern; it's
  the material's natural slip-line/microstructure crosshatch texture. One
  test image (light microscopy) already shows a visible crack forming
  that isn't present in its reference image. Each pair also has a small
  hand-drawn `X` fiducial mark that shifts slightly between reference and
  loaded image — useful as an eyeball sanity check, not a precision
  ground truth.
- Machine: Apple M2 Max (macOS, arm64), no NVIDIA/CUDA GPU. PyTorch is not
  yet installed. No existing virtualenv in the repo.
- Repo already has a notebook-template convention
  (`notebooks/00_eda_and_data_qc_template.ipynb`, etc.) we should stay
  consistent with.

## Goals (v1 baseline)

1. **Synthetic data generator**: produce (I0, I1, u_gt, v_gt) training
   pairs with known dense displacement, built by warping crops of the
   *real* reference images (not idealized dot speckle) so the texture
   statistics match what the model will see at inference time. Warps
   combine a smooth random displacement field with occasional localized
   shear-band/discontinuity injection, plus noise/blur/brightness
   augmentation to span light-microscopy-to-SEM-like conditions.
2. **Classical FFT phase-correlation baseline**: a fast, vectorized,
   grid-based cross-correlation method with sub-pixel peak refinement.
   This is the speed/accuracy yardstick, and doubles as a fallback /
   confidence signal the spec explicitly wants for critical regions.
3. **Learned dense-displacement CNN**: a compact, patch-based
   encoder-decoder trained on the synthetic generator, regressing u, v
   directly; strain fields εxx, εyy, εxy derived from u, v by finite
   differences (physically consistent, no separate strain head needed to
   hit a working v1).
4. **Benchmark harness**: side-by-side accuracy (end-point error in pixels
   and derived strain error, on held-out synthetic data) and speed
   (ms/image) for the classical baseline vs. the learned model, matching
   the comparison the task spec asks for (Section 6).
5. **Demo pipeline**: run both methods on the 4 real sample images (2
   pairs) and produce colour-map overlays of u, v, strain, a simple
   confidence map, and reported runtime — as a notebook, consistent with
   the repo's existing template style.
6. **Submission-ready README**: a short README under `AI_DIC/`
   describing the approach, how to run it, and the benchmark results,
   since the hackathon submission needs a publicly accessible code link
   with a README. (The ~2-min video and 1-2 page summary are the user's
   to produce, not part of this plan.)

## Non-Goals (explicitly deferred past v1)

- Incremental/accumulated tracking across long image sequences (the
  spec's "previous result as initial guess" / image-n-vs-n-1 mode for
  large deformations). We only have single reference/current pairs today.
- Explicit crack segmentation or discontinuity-aware flow modeling.
  v1's confidence map may dip near high-residual regions (which includes
  cracks) but there's no dedicated crack detector.
- A learned cost-volume / RAFT-or-PWC-Net-style optical-flow network
  (this was "approach 3" when options were discussed). Documented as the
  natural accuracy upgrade path, not built now.
- Any live hardware/microscope/testing-machine integration, or consuming
  a force-displacement CSV. We don't have that data; "live" is simulated
  by running the pipeline on static images and reporting per-image
  runtime.
- Hyperparameter tuning for state-of-the-art accuracy. v1 needs to be
  honest and working, not optimal.

## Anti-Goals

- No GUI/dashboard beyond notebook visualizations.
- No downloading of external datasets; synthetic data is generated from
  the real reference images already provided.
- Don't block on missing metadata (pixel size, ROI, CSV) — treat them as
  optional inputs with sensible stand-ins (e.g., ROI defaults to whole
  image minus a border; pixel size defaults to 1 px = 1 unit unless
  supplied).

## Constraints

- Must run entirely on the local Apple Silicon machine: PyTorch with the
  MPS backend (no CUDA). Model and training patch size need to stay small
  enough to train in a single working session (minutes to low hours), not
  requiring a cluster.
- Full-resolution images (up to 3072×2304) are too large to feed directly
  through a dense-regression network at interactive speed on this
  hardware; training and inference both operate on patches/crops (e.g.
  256×256), tiled back together for full-image demo output.
- No existing Python environment in the repo; one needs to be created.

## Approaches Considered

Three options were laid out; (1) and (2) were selected to build now, (3)
deferred.

1. **Classical FFT phase-correlation baseline (not ML).** Vectorized
   batched cross-correlation per grid point, sub-pixel peak fit. Cheap to
   build, very fast, interpretable. Chosen as the required speed/accuracy
   yardstick and as a confidence/fallback mechanism.
2. **Direct learned dense-regression CNN.** Small U-Net-ish encoder-decoder
   over stacked reference+current patches, regressing u, v, trained on
   synthetic warped pairs. Simplest complete "ML/AI model" to get
   end-to-end on this hardware. Chosen as the v1 learned model.
3. **Learned cost-volume optical-flow net (PWC-Net/RAFT-style, lite).**
   Likely better sub-pixel accuracy, matches how production optical-flow
   networks work, but meaningfully more implementation and training time.
   Deferred as the documented upgrade path once (1)+(2) are proven out.

## Decided

- Build (1) classical FFT baseline and (2) learned CNN baseline now; skip
  (3) for v1.
- Strain computed by differentiating the predicted displacement field
  rather than a separate network head.
- Synthetic pairs are generated by warping crops of the real provided
  reference images, not purely synthetic dot patterns, to minimize
  sim-to-real gap given the natural-texture nature of this data.
- Confidence for v1 is a lightweight proxy (e.g. photometric residual
  between I1 and I0 warped by the predicted field), not a trained,
  calibrated confidence head.
- Project gets its own Python virtualenv (PyTorch + MPS, numpy, scipy,
  matplotlib, jupyter) since none exists in the repo yet.

## Proposed Code Layout

```
AI_DIC/
  docs/
    2026-12-15-ai-dic-baseline-design.md   (this file)
  src/aidic/
    synth.py        # synthetic warp-field + pair generator
    dataset.py       # torch Dataset wrapping the generator
    model.py         # compact displacement-regression CNN
    classical.py      # FFT phase-correlation baseline
    strain.py         # displacement -> strain utilities
    metrics.py        # EPE / RMSE / timing helpers
    viz.py            # colormap overlay plotting
  notebooks/
    01_synthetic_data_demo.ipynb
    02_train_baseline_model.ipynb
    03_benchmark_and_demo.ipynb
  checkpoints/        (gitignored)
```

## Left to the Builder

- Exact synthetic warp-field parametrization (smooth random field
  generation method, magnitude ranges, how/when shear-band or crack-like
  discontinuities get injected, noise/blur/brightness augmentation
  ranges).
- Exact network architecture (depth/width/receptive field), loss
  function (e.g. L1/EPE plus a smoothness term), training schedule,
  patch size, and batch size, chosen to fit comfortably on the M2 Max.
  FFT baseline's grid spacing and subset size.
- Exact metrics reported and how the benchmark table/notebook is laid
  out.
- Whether to vendor this as a standalone package (`src/aidic`) importable
  from notebooks via a local editable install, or keep it notebook-first
  with shared code in plain `.py` modules imported by relative path — the
  layout above assumes the latter unless a cleaner option turns up.
