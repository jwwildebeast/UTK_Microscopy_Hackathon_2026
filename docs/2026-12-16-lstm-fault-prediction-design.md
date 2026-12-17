# LSTM Fault Prediction: Design Doc

Date: 2026-12-16
Status: approved, pending plan review

## Intent and Why

The existing AI-DIC pipeline (`classical.py`, `model.py`, `pipeline.py`) estimates
displacement/strain for one reference/current image *pair* at a time. This design adds
a second, independent capability on top of it: given a *sequence* of frames of a
specimen under increasing load, predict that a fault (crack onset / failure) is
imminent before it happens, using an LSTM over per-frame strain/confidence summary
statistics.

This is explicitly a new, additive capability, developed on its own branch
(`worktree-lstm-fault-prediction`, based on `dev_jw`), not a replacement or
modification of the existing per-pair pipeline. No file under the existing
`classical.py` / `model.py` / `pipeline.py` / `strain.py` / `synth.py` / `dataset.py`
is edited by this work — everything here is new files that *consume* those modules'
existing public functions unchanged.

## Decisions

**Input representation: per-frame scalar features, not raw fields.** A plain `nn.LSTM`
over a short feature vector per frame is far cheaper to train and reason about than a
ConvLSTM over full 2D fields, and is enough to prototype whether the task is learnable
at all. Raw-field (ConvLSTM) modeling is out of scope for this design.

**Train on pipeline output, not synthetic ground truth.** The LSTM is trained on
features computed from `pipeline.process_frame`'s *estimated* strain/confidence (CNN
prediction + classical fallback, with their existing noise), not on the synthetic
generator's clean ground-truth displacement field. Training on ground truth would
overstate accuracy relative to real deployment, where ground truth is never available.

**One fixed reference frame per sequence, consistent with `run_live_pipeline`.**
`pipeline.run_live_pipeline(model, device, reference_image, current_images)` already
compares one fixed reference against a list of current frames and returns one result
dict per frame — exactly the per-frame measurement sequence this design needs, with
zero changes to `pipeline.py`. The synthetic sequence generator therefore produces one
reference image plus a list of "current" frames with cumulative, growing deformation
against that same reference (not frame-to-frame incremental pairs).

**Label: per-timestep binary "fault within horizon," not whole-sequence or
regression.** `label[i] = 1.0` if the sequence has a scheduled failure onset at frame
`fail_frame` and `i >= fail_frame - horizon` (and stays `1.0` for every frame at or
after `fail_frame`, i.e. the "fault is imminent or occurring" state does not turn back
off); otherwise `0.0`. A sequence with no scheduled failure (`fail_frame = None`) is
all-zero. This is a many-to-many sequence label, matching the live/online use pattern
("at this frame, is a fault imminent?") rather than a single end-of-sequence verdict.

**Ensemble is K independently-trained LSTMs averaged at inference, not a joint
architecture.** `FaultLSTMEnsemble` wraps `K` separately-constructed `FaultLSTM`
instances (distinct seeds), and reports both the mean predicted probability and the
standard deviation across members at each timestep — the latter as a cheap uncertainty
signal, deliberately not engineered further than that for this design.

## New files (all additive; nothing existing is modified)

- `src/aidic/sequence_synth.py` — synthetic frame-sequence generator
- `src/aidic/sequence_features.py` — per-frame feature vector extraction
- `src/aidic/fault_lstm.py` — `FaultLSTM` model, loss, checkpoint I/O, `FaultLSTMEnsemble`
- `src/aidic/sequence_dataset.py` — `SyntheticFaultDataset` (torch `Dataset`)
- `src/aidic/train_fault_lstm.py` — `train_fault_lstm` training loop, mirrors `train.py`'s
  `train()` (model-definition and training-loop modules are already separate files in
  this codebase: `model.py` vs. `train.py`)
- `scripts/run_lstm_training.py` — CLI entry point, mirrors `scripts/run_training.py`;
  not unit tested, same as `run_training.py` today
- `notebooks/06_lstm_fault_prediction_demo.ipynb` — worked demo
- `tests/test_sequence_synth.py`, `tests/test_sequence_features.py`,
  `tests/test_fault_lstm.py`, `tests/test_sequence_dataset.py`,
  `tests/test_train_fault_lstm.py`

## Exact interfaces

### `sequence_synth.py`

```python
def make_synthetic_sequence(
    reference_crop: np.ndarray,
    rng: np.random.Generator,
    n_frames: int = 30,
    max_disp_px_start: float = 2.0,
    max_disp_px_end: float = 8.0,
    length_scale_px: float = 60.0,
    fail_prob: float = 0.5,
    fail_horizon_frac: tuple[float, float] = (0.5, 0.9),
    crack_growth_px: float = 0.6,
) -> dict:
    """Returns {"reference": np.ndarray, "current_frames": list[np.ndarray],
    "fail_frame": int | None}. `fail_frame` is an index into `current_frames`
    (0-based) or None if this sequence never fails."""
```

Builds on `synth.smooth_random_field` and `synth.warp_image`/`synth.augment_image`
unchanged (imported, not modified). Displacement direction is sampled once per
sequence (`smooth_random_field(shape, max_disp_px=1.0, length_scale_px, rng)`) and
scaled by a per-frame magnitude that ramps linearly from `max_disp_px_start` to
`max_disp_px_end` across `n_frames` — this gives smooth, monotonically growing
cumulative deformation with a consistent spatial pattern ("increasing load"), rather
than an independently-resampled field every frame.

Crack growth after `fail_frame` is implemented locally in this file (a line location
sampled once per sequence, reused every subsequent frame with growing `jump_px`),
not via `synth.inject_crack` — that existing function re-randomizes the crack's line
on every call, which would make the crack jump to a new location each frame instead of
growing in place. This is a deliberate, self-contained duplication of
`inject_crack`'s small line-distance math, not a modification of `synth.py`.

### `sequence_features.py`

```python
FEATURE_NAMES: list[str]  # len 20, fixed order (see below)

def featurize(result: dict, prev_result: dict | None = None) -> np.ndarray:
    """Returns a float32 array of shape (20,). `result` is a `pipeline.process_frame`
    output dict. If `prev_result` is given, the last 10 entries are frame-to-frame
    deltas of the first 10; otherwise they are 0.0 (not omitted — the vector is always
    length 20)."""
```

Feature order (indices 0-9, base; 10-19, delta of the same quantity):
`mean(exx), std(exx), mean(eyy), std(eyy), mean(exy), std(exy), mean(von_mises),
max(von_mises), mean(confidence), min(confidence)`, where `exx/eyy/exy` come from
`result["strain"]`, `von_mises` from `result["von_mises"]`, and `confidence` from
`result["confidence_grid"]["confidence"]` (a 1D array, one value per classical grid
point — see `fallback.py`).

### `fault_lstm.py`

```python
class FaultLSTM(nn.Module):
    def __init__(self, input_size: int = 20, hidden_size: int = 32, num_layers: int = 1): ...
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, input_size) -> logits (pre-sigmoid): (batch, seq_len)."""

def fault_loss(logits: torch.Tensor, labels: torch.Tensor, pos_weight: float | None = None) -> torch.Tensor:
    """BCEWithLogitsLoss over (batch, seq_len) logits/labels."""

def save_fault_checkpoint(model: FaultLSTM, path, input_size: int, hidden_size: int, num_layers: int) -> None: ...

def load_fault_checkpoint(checkpoint_path, device="auto") -> FaultLSTM: ...

class FaultLSTMEnsemble:
    def __init__(self, members: list[FaultLSTM]): ...
    def predict_proba(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (mean_proba, std_proba), each (batch, seq_len): sigmoid(forward(x))
        for every member, averaged and reduced to std across the member dimension."""
```

### `train_fault_lstm.py`

```python
def train_fault_lstm(
    reference_paths: list[str],
    displacement_model: DisplacementNet,
    epochs: int = 10,
    batch_size: int = 8,
    device: DeviceLike = "auto",
    checkpoint_path: str = "checkpoints/fault_lstm.pt",
    dataset_length: int = 200,
    n_frames: int = 30,
    horizon: int = 5,
    patch_size: int = 64,
    hidden_size: int = 32,
    num_layers: int = 1,
    pos_weight: float | None = None,
    lr: float = 1e-3,
    seed: int | None = 0,
) -> dict:
    """Trains one `FaultLSTM` on a `SyntheticFaultDataset` built from
    `reference_paths` and `displacement_model`. Returns {"loss": list[float],
    "device": str}; saves a checkpoint via `save_fault_checkpoint`. Mirrors
    `train.train()`'s loop/checkpoint structure exactly."""
```

### `sequence_dataset.py`

```python
class SyntheticFaultDataset(Dataset):
    def __init__(
        self,
        reference_paths: list[str],
        model: DisplacementNet,
        device: DeviceLike = "cpu",
        n_frames: int = 30,
        horizon: int = 5,
        patch_size: int = 64,
        length: int = 500,
        max_disp_px_start: float = 2.0,
        max_disp_px_end: float = 8.0,
        length_scale_px: float = 60.0,
        fail_prob: float = 0.5,
        step: int = 16,
        subset: int = 16,
        search: int = 3,
        seed: int | None = 0,
    ): ...
    def __len__(self) -> int: ...
    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Returns {"features": (n_frames, 20) float32, "labels": (n_frames,) float32 in {0.0, 1.0}}."""
```

Pads the crop before calling `make_synthetic_sequence`, same convention as
`dataset.SyntheticDICDataset` (pad by `ceil(max_disp_px_end) + 8`, crop back to
`patch_size` after). For each current frame, calls `pipeline.process_frame(model,
device, reference, current_frame, step=step, subset=subset, search=search)` unchanged,
then `sequence_features.featurize(result, prev_result)`. Labels per the formula in
Decisions above, computed directly from the generator's `fail_frame` and `horizon`.

## Known limitations (explicitly out of scope for this design)

- Crack location is fixed once failure starts, but is independent across frames
  *before* `fail_frame`'s random re-roll of `smooth_random_field`'s direction field —
  i.e. only one direction field per sequence, not per-fault-event realism beyond that.
- No raw-field (ConvLSTM) variant.
- No calibration against real (non-synthetic) time-lapse data — there is none
  available for this project.
- `FaultLSTMEnsemble`'s uncertainty (std across members) is reported, not consumed by
  any decision rule (e.g. a confidence-gated alarm) — that is left for a follow-up.
