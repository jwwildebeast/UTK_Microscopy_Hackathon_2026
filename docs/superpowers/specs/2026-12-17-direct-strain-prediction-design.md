# Direct strain prediction (CNN predicts displacement + strain)

## Intent / why

`DisplacementNet` currently predicts only the displacement field (u, v).
Strain (`exx`, `eyy`, `exy`) and the derived principal/von Mises strains are
computed afterward as a classical, non-learned post-processing step
(`np.gradient` on the predicted displacement; see `src/aidic/strain.py` and
`src/aidic/pipeline.py`).

The hackathon task brief (`AI_DIC/Task_Description_AI_DIC.pdf`, Section 3)
explicitly allows either approach: "estimate strains directly or derive them
from the displacements." We want a version that does the former, so we can
compare direct-vs-derived strain accuracy as part of the benchmark story.

## Goals

- The network outputs displacement (u, v) **and** strain (exx, eyy, exy)
  directly, from one forward pass.
- Training supervises both displacement and strain against exact synthetic
  ground truth.
- The existing gradient-derivation path keeps working (as a comparison
  baseline), not replaced.
- `pipeline.py` and `benchmark.py` can report both the learned-direct strain
  and the classically-derived-from-predicted-u,v strain, so the notebook can
  show which is more accurate.

## Non-goals / anti-goals

- No learned confidence head. Confidence stays as the existing classical
  correlation cross-check (`fallback.py`); a learned confidence target would
  be circular (trained against the network's own error) and is a separate
  research question.
- No learned principal strains / von Mises. These are exact algebraic
  functions of (exx, eyy, exy); there's nothing for a network to learn there,
  they stay as deterministic post-processing on whichever strain channels
  (direct or derived) are selected.
- Not a new architecture family — reuse the existing U-Net encoder/decoder.
- Not replacing existing checkpoints/tests for the displacement-only model;
  this is an additive, flagged capability.

## Constraints

- Ground-truth strain for training must stay "exact" in the same sense the
  existing displacement ground truth is exact: computed once from the known
  synthetic (u, v) warp field at dataset-build time, never from a model's
  own prediction.
- Must not change `displacement_to_strain`'s existing scale-invariance
  behavior (it intentionally ignores `pixel_size`); any new direct-strain
  path keeps strain dimensionless the same way.
- Keep backward compatibility: existing checkpoints (2-channel output) and
  existing tests must keep passing unmodified.

## Approaches considered

1. **Shared decoder, extra output channels (chosen).** Extend the U-Net's
   final `1x1` conv from 2 -> 5 channels (u, v, exx, eyy, exy), controlled by
   a `predict_strain: bool` constructor flag. Cheapest change, and strain and
   displacement need the same local receptive field / spatial features, so
   sharing the decoder is reasonable.
2. **Separate strain decoder head off the shared encoder.** Two decoder
   branches from one encoder trunk (displacement branch, strain branch).
   More expressive (lets strain use a different upsampling path), but adds
   real parameter count and complexity for a hackathon-scoped experiment.
   Rejected for now as more than this task needs.
3. **Two independent networks** (one for displacement, one for strain).
   Simplest to reason about in isolation, but doubles runtime and params,
   and loses any shared-feature benefit. Runtime is explicitly a scored
   criterion in the brief, so this is the weakest option on the task's own
   terms. Rejected.

Chosen: **Approach 1**.

## Design

### Model (`src/aidic/model.py`)

- `DisplacementNet.__init__` gains `predict_strain: bool = False`. When
  `True`, `out_conv` has `out_channels=5` instead of `2`.
- `forward`: when `predict_strain`, split the 5 channels into
  `disp = out[:, :2]` (still passed through `max_disp_px * tanh` as today)
  and `strain = out[:, 2:]` (no tanh squashing — strain isn't bounded the
  same way displacement is; leave it linear, or a mild unbounded activation
  if training proves unstable). Return a tuple `(disp, strain)` when
  `predict_strain=True`, matching today's single-tensor return otherwise, so
  non-strain callers (existing tests, old checkpoints) are untouched.
- `load_checkpoint` reads a `predict_strain` field from the checkpoint dict
  (default `False` for old checkpoints) and passes it to the constructor.
- New loss function `displacement_strain_loss(pred_disp, pred_strain,
  target_disp, target_strain, strain_weight=1.0, smoothness_weight=0.1)`:
  existing `displacement_loss` data+smoothness term, plus an L1 term on
  strain, weighted by `strain_weight`.

### Synthetic data (`src/aidic/synth.py`, `src/aidic/dataset.py`)

- `make_synthetic_pair` additionally computes ground-truth strain by calling
  `displacement_to_strain(u, v)` on the exact synthetic field (before
  warping/noise), returning `exx`, `eyy`, `exy` alongside `I0`, `I1`, `u`,
  `v`.
- `SyntheticDICDataset.__getitem__` crops and returns the three strain
  channels the same way it already crops `u`/`v`, as a stacked
  `strain: torch.Tensor` of shape `(3, H, W)`.

### Training (`src/aidic/train.py`)

- `train(..., predict_strain: bool = False, strain_weight: float = 1.0)`.
  When `True`, builds `DisplacementNet(predict_strain=True)`, unpacks the
  tuple output, and calls `displacement_strain_loss`. Checkpoint gains a
  `predict_strain` field.

### Pipeline (`src/aidic/pipeline.py`)

- `process_frame` gains `strain_source: Literal["direct", "derived"] =
  "derived"` (default keeps today's behavior/back-compat). When the model
  was built with `predict_strain=True` and `strain_source="direct"`, use the
  network's own strain channels directly instead of calling
  `displacement_to_strain(u, v)`. Principal/von Mises are computed from
  whichever `strain` dict is in play, same as today.

### Benchmark (`src/aidic/benchmark.py`)

- When benchmarking a `predict_strain=True` model, additionally compute a
  strain error metric (reuse `end_point_error`-style L1/RMSE, but on
  `exx`/`eyy`/`exy`) for both the direct strain output and the
  classically-derived-from-predicted-u,v strain, against the exact synthetic
  ground-truth strain. This produces the direct-vs-derived comparison.

### Notebook (`notebooks/03_benchmark_and_demo.ipynb`)

- Add a cell training/loading a `predict_strain=True` model and a comparison
  table/plot: classical-derived strain error vs. CNN-derived strain error vs.
  CNN-direct strain error.

## Left to the builder

- Exact strain-loss weighting (`strain_weight` default) — tune empirically;
  start at `1.0` and adjust if displacement accuracy regresses.
- Whether the new 5-channel head needs an activation on the strain channels
  at all (plain linear output is the simplest starting point).
- Naming of the new checkpoint path (don't overwrite the existing
  `checkpoints/displacement_net.pt`).
