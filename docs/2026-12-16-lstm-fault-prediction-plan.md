# LSTM Fault Prediction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a sequence-based fault-prediction capability (synthetic time-series generator → per-frame feature extraction → LSTM/LSTM-ensemble → training script → demo notebook) on top of the existing per-pair AI-DIC pipeline, without modifying any existing file.

**Architecture:** New, additive modules under `src/aidic/` that consume the existing `pipeline.process_frame`, `strain.py`, `synth.py` and `model.py` public functions unchanged. A synthetic generator schedules a growing-displacement sequence with an optional scheduled failure frame; a feature extractor reduces each frame's `process_frame` output to a fixed-length vector; a plain `nn.LSTM` (plus a thin ensemble wrapper) is trained on those per-timestep vectors to predict a binary "fault within horizon" label.

**Tech Stack:** Python, PyTorch (`nn.LSTM`, `BCEWithLogitsLoss`), NumPy, pytest — same stack as the rest of this repo, no new dependencies.

**Spec:** `docs/2026-12-16-lstm-fault-prediction-design.md`

## Global Constraints

- No existing file is modified: `classical.py`, `model.py`, `pipeline.py`, `strain.py`, `synth.py`, `dataset.py`, `train.py` are imported from, never edited.
- Feature vectors are always length 20, `dtype=float32`, in the fixed order given in the spec's `FEATURE_NAMES` — regardless of whether `prev_result` is passed to `featurize`.
- `fail_frame` is an index into `current_frames` (0-based) or `None`; `label[i] = 1.0` iff `fail_frame is not None and i >= fail_frame - horizon`, else `0.0`.
- Synthetic sequence cropping/padding follows `dataset.SyntheticDICDataset`'s existing convention: pad by `ceil(max_disp_px_end) + 8` before warping, crop back to `patch_size` after.
- All new torch tensors are `float32` (MPS has no float64 support — same rule `pipeline.py` already follows).
- Test models use `DisplacementNet(base_channels=4, ...)` and small `step`/`subset`/`search` (mirrors `tests/test_pipeline.py::_tiny_model`), so the suite stays fast.

## Review Focus

- A sequence with no scheduled failure (`fail_frame = None`): labels must be all-zero, and the label formula must not crash comparing `None` to an int. → tested in Task 5.
- `fail_frame` at or near frame 0 (horizon window extends before the sequence start): label computation must not index negatively or raise, it must just saturate to all frames before `fail_frame` being `1.0`. → tested in Task 5.
- `FaultLSTMEnsemble` with a single member (`K=1`): `predict_proba`'s std-across-members must be well-defined (all zeros), not `NaN` or a crash from a degenerate-dimension reduction. → tested in Task 4.
- A classical grid with very few points (small `patch_size` relative to `step`/`subset`/`search` margin) still yields a non-empty `confidence_grid["confidence"]` for every call `featurize` receives in the dataset; `featurize` itself assumes a non-empty array (`mean`/`min` of empty raises) and documents that assumption rather than silently returning `NaN` — tested by exercising `featurize` through the same small `patch_size`/`step`/`subset`/`search` values the dataset task uses, confirming they stay valid together. → tested in Task 2 and Task 5.
- `featurize`'s delta features on the very first frame (`prev_result=None`) must be exactly `0.0`, not `NaN` or omitted (vector must still be length 20). → tested in Task 2.

---

### Task 1: Synthetic sequence generator

**Files:**
- Create: `src/aidic/sequence_synth.py`
- Test: `tests/test_sequence_synth.py`

**Interfaces:**
- Consumes: `aidic.synth.smooth_random_field(shape, max_disp_px, length_scale_px, rng) -> (u, v)`, `aidic.synth.warp_image(image, u, v) -> np.ndarray`, `aidic.synth.augment_image(image, rng) -> np.ndarray` (all unchanged, imported only).
- Produces: `make_synthetic_sequence(reference_crop, rng, n_frames=30, max_disp_px_start=2.0, max_disp_px_end=8.0, length_scale_px=60.0, fail_prob=0.5, fail_horizon_frac=(0.5, 0.9), crack_growth_px=0.6) -> dict` with keys `"reference"` (`np.ndarray`, same shape as `reference_crop`), `"current_frames"` (`list[np.ndarray]`, length `n_frames`, each same shape), `"fail_frame"` (`int | None`, index into `current_frames`). Later tasks (5) call this directly.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
from aidic.sequence_synth import make_synthetic_sequence

def _crop(seed=0, size=96):
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 1.0, size=(size, size)).astype(np.float32)

def test_output_shapes_and_keys():
    rng = np.random.default_rng(0)
    out = make_synthetic_sequence(_crop(), rng, n_frames=10)
    assert set(out.keys()) == {"reference", "current_frames", "fail_frame"}
    assert out["reference"].shape == (96, 96)
    assert len(out["current_frames"]) == 10
    assert all(f.shape == (96, 96) for f in out["current_frames"])
    assert out["fail_frame"] is None or 0 <= out["fail_frame"] < 10

def test_fail_prob_zero_means_no_failure():
    rng = np.random.default_rng(1)
    out = make_synthetic_sequence(_crop(), rng, n_frames=10, fail_prob=0.0)
    assert out["fail_frame"] is None

def test_fail_prob_one_always_schedules_a_failure():
    rng = np.random.default_rng(2)
    out = make_synthetic_sequence(_crop(), rng, n_frames=10, fail_prob=1.0)
    assert out["fail_frame"] is not None

def test_deterministic_given_seeded_rng():
    out_a = make_synthetic_sequence(_crop(), np.random.default_rng(42), n_frames=8)
    out_b = make_synthetic_sequence(_crop(), np.random.default_rng(42), n_frames=8)
    assert out_a["fail_frame"] == out_b["fail_frame"]
    for fa, fb in zip(out_a["current_frames"], out_b["current_frames"]):
        np.testing.assert_array_equal(fa, fb)

def test_frames_after_fail_frame_differ_more_from_reference_than_before_it():
    # crack growth after fail_frame should add a visible discontinuity on top
    # of the smooth ramp, so late-sequence frames deviate more than an equal
    # number of early frames did.
    rng = np.random.default_rng(7)
    out = make_synthetic_sequence(_crop(size=128), rng, n_frames=20, fail_prob=1.0, crack_growth_px=3.0)
    fail = out["fail_frame"]
    assert fail is not None and fail < 19
    ref = out["reference"]
    early_diff = np.abs(out["current_frames"][0].astype(np.float32) - ref).mean()
    late_diff = np.abs(out["current_frames"][-1].astype(np.float32) - ref).mean()
    assert late_diff > early_diff
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_sequence_synth.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'aidic.sequence_synth'`

- [ ] **Step 3: Implement `make_synthetic_sequence` in `src/aidic/sequence_synth.py`**

Sample the displacement *direction* once per sequence via
`smooth_random_field(reference_crop.shape, max_disp_px=1.0, length_scale_px, rng)` (gives
a unit-scale smooth field), then for frame `i` (0-indexed) scale it by
`max_disp_px_start + (max_disp_px_end - max_disp_px_start) * (i + 1) / n_frames` to get
that frame's cumulative `(u, v)`. Decide `fail_prob`/`fail_frame` once via
`rng.random() < fail_prob` and `int(round(rng.uniform(*fail_horizon_frac) * n_frames))`.
For frames at or after `fail_frame`, add a fixed-geometry growing crack: sample one
random point and direction *once* (same small line-distance formula as
`synth._random_line_distance`, reimplemented locally here rather than imported, since
the existing `inject_crack` re-randomizes its line on every call and would make the
crack jump location frame-to-frame instead of growing in place), and add
`crack_growth_px * (i - fail_frame + 1)` along that fixed line to `u, v` for
`i >= fail_frame`. Warp the base reference crop with each frame's `(u, v)` via
`warp_image`, then `augment_image` each of `reference` and every current frame (fresh
`rng` draws per call, matching `synth.make_synthetic_pair`'s pattern) for sensor-noise
realism.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_sequence_synth.py -v`
Expected: PASS (5 tests)

- [ ] **Step 5: Commit**

```bash
git add src/aidic/sequence_synth.py tests/test_sequence_synth.py
git commit -m "add synthetic time-series generator for fault prediction"
```

---

### Task 2: Per-frame feature extraction

**Files:**
- Create: `src/aidic/sequence_features.py`
- Test: `tests/test_sequence_features.py`

**Interfaces:**
- Consumes: a `pipeline.process_frame`-shaped dict (`result["strain"]["exx"/"eyy"/"exy"]` as 2D `np.ndarray`, `result["von_mises"]` as 2D `np.ndarray`, `result["confidence_grid"]["confidence"]` as 1D `np.ndarray`) — the exact shape `tests/test_pipeline.py::test_process_frame_returns_expected_keys_and_shapes` already pins.
- Produces: `FEATURE_NAMES: list[str]` (length 20) and `featurize(result: dict, prev_result: dict | None = None) -> np.ndarray` (shape `(20,)`, `dtype=float32`). Task 5 calls this directly, once per frame, threading each frame's `result` in as the next call's `prev_result`.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
from aidic.model import DisplacementNet
from aidic.pipeline import process_frame
from aidic.sequence_features import FEATURE_NAMES, featurize

def _tiny_model():
    return DisplacementNet(base_channels=4, max_disp_px=5.0)

def _tiny_result(seed=0, size=64):
    rng = np.random.default_rng(seed)
    ref = rng.normal(size=(size, size)).astype(np.float32)
    cur = rng.normal(size=(size, size)).astype(np.float32)
    return process_frame(_tiny_model(), "cpu", ref, cur, step=16, subset=16, search=3)

def test_feature_names_length_matches_output_shape():
    assert len(FEATURE_NAMES) == 20
    assert len(set(FEATURE_NAMES)) == 20

def test_featurize_returns_fixed_length_float32_vector():
    out = featurize(_tiny_result())
    assert out.shape == (20,)
    assert out.dtype == np.float32

def test_featurize_without_prev_result_zeros_the_delta_half():
    out = featurize(_tiny_result())
    np.testing.assert_array_equal(out[10:], np.zeros(10, dtype=np.float32))

def test_featurize_with_prev_result_fills_nonzero_deltas_when_inputs_differ():
    r1 = _tiny_result(seed=1)
    r2 = _tiny_result(seed=2)
    out = featurize(r2, prev_result=r1)
    base_2 = featurize(r2)[:10]
    base_1 = featurize(r1)[:10]
    np.testing.assert_allclose(out[10:], base_2 - base_1, atol=1e-5)

def test_featurize_base_values_match_direct_numpy_reduction():
    result = _tiny_result()
    out = featurize(result)
    conf = result["confidence_grid"]["confidence"]
    assert out[0] == np.float32(result["strain"]["exx"].mean())
    assert out[8] == np.float32(conf.mean())
    assert out[9] == np.float32(conf.min())
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_sequence_features.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'aidic.sequence_features'`

- [ ] **Step 3: Implement `FEATURE_NAMES` and `featurize` in `src/aidic/sequence_features.py`**

`FEATURE_NAMES` lists, in order: `mean_exx, std_exx, mean_eyy, std_eyy, mean_exy,
std_exy, mean_von_mises, max_von_mises, mean_confidence, min_confidence`, then the same
10 names each prefixed `delta_`. `featurize` computes the 10 base values with
`np.mean`/`np.std`/`np.max`/`np.min` on the four arrays named above, casts to
`np.float32`, then computes the last 10 as `(base - featurize(prev_result)[:10])` when
`prev_result is not None` else `np.zeros(10, dtype=np.float32)` — guard the recursive
call so it only ever recurses one level (call a private `_base_features(result)`
helper from both branches rather than recursing into `featurize` itself).

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_sequence_features.py -v`
Expected: PASS (5 tests)

- [ ] **Step 5: Commit**

```bash
git add src/aidic/sequence_features.py tests/test_sequence_features.py
git commit -m "add per-frame feature extraction for fault prediction"
```

---

### Task 3: FaultLSTM model, loss, and checkpoint I/O

**Files:**
- Create: `src/aidic/fault_lstm.py` (this task only; `FaultLSTMEnsemble` is Task 4, same file)
- Test: `tests/test_fault_lstm.py` (this task's tests only; Task 4 appends to this file)

**Interfaces:**
- Consumes: nothing from earlier tasks (pure `torch`/`nn` module).
- Produces: `FaultLSTM(input_size=20, hidden_size=32, num_layers=1)` with `.forward(x: torch.Tensor) -> torch.Tensor` (`x` shape `(batch, seq_len, input_size)`, returns logits shape `(batch, seq_len)`); `fault_loss(logits, labels, pos_weight=None) -> torch.Tensor`; `save_fault_checkpoint(model, path, input_size, hidden_size, num_layers) -> None`; `load_fault_checkpoint(checkpoint_path, device="auto") -> FaultLSTM`. Task 4 (`FaultLSTMEnsemble`) and Task 6 (`train_fault_lstm`) both construct and checkpoint `FaultLSTM` through these exact names.

- [ ] **Step 1: Write the failing tests**

```python
import torch
from aidic.fault_lstm import FaultLSTM, fault_loss, save_fault_checkpoint, load_fault_checkpoint

def test_forward_shape():
    model = FaultLSTM(input_size=20, hidden_size=8, num_layers=1)
    x = torch.randn(3, 12, 20)
    logits = model(x)
    assert logits.shape == (3, 12)

def test_fault_loss_is_scalar_and_decreases_toward_correct_logits():
    labels = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    wrong_logits = torch.tensor([[5.0, 5.0, -5.0, -5.0]])
    right_logits = torch.tensor([[-5.0, -5.0, 5.0, 5.0]])
    assert fault_loss(wrong_logits, labels).shape == ()
    assert fault_loss(right_logits, labels).item() < fault_loss(wrong_logits, labels).item()

def test_fault_loss_pos_weight_increases_loss_on_missed_positive():
    labels = torch.tensor([[1.0]])
    logits = torch.tensor([[-5.0]])  # confidently wrong on the one positive
    assert fault_loss(logits, labels, pos_weight=5.0).item() > fault_loss(logits, labels).item()

def test_checkpoint_roundtrip_preserves_predictions(tmp_path):
    model = FaultLSTM(input_size=20, hidden_size=8, num_layers=1)
    model.eval()
    x = torch.randn(2, 5, 20)
    with torch.no_grad():
        before = model(x)
    ckpt = tmp_path / "fault_lstm.pt"
    save_fault_checkpoint(model, str(ckpt), input_size=20, hidden_size=8, num_layers=1)
    loaded = load_fault_checkpoint(str(ckpt), device="cpu")
    loaded.eval()
    with torch.no_grad():
        after = loaded(x)
    torch.testing.assert_close(before, after)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_fault_lstm.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'aidic.fault_lstm'`

- [ ] **Step 3: Implement `FaultLSTM`, `fault_loss`, `save_fault_checkpoint`, `load_fault_checkpoint` in `src/aidic/fault_lstm.py`**

`FaultLSTM.__init__` builds `nn.LSTM(input_size, hidden_size, num_layers,
batch_first=True)` plus `nn.Linear(hidden_size, 1)`; `forward` runs the LSTM, applies
the linear head to every timestep's hidden state, and squeezes the trailing size-1 dim
to return `(batch, seq_len)`. `fault_loss` is
`nn.functional.binary_cross_entropy_with_logits(logits, labels, pos_weight=...)`,
passing `pos_weight` as a scalar tensor only when not `None`. `save_fault_checkpoint`
mirrors `model.py`'s checkpoint dict shape (CPU state dict + the three constructor
args, so `load_fault_checkpoint` can rebuild the exact architecture) and
`load_fault_checkpoint` mirrors `model.load_checkpoint`'s device-resolution via
`aidic.device.get_device`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_fault_lstm.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add src/aidic/fault_lstm.py tests/test_fault_lstm.py
git commit -m "add FaultLSTM model, loss, and checkpoint I/O"
```

---

### Task 4: FaultLSTMEnsemble

**Files:**
- Modify: `src/aidic/fault_lstm.py` (append; Task 3's `FaultLSTM`/`fault_loss`/checkpoint functions are unchanged)
- Modify: `tests/test_fault_lstm.py` (append)

**Interfaces:**
- Consumes: `FaultLSTM` and its `.forward` exactly as Task 3 defined them.
- Produces: `FaultLSTMEnsemble(members: list[FaultLSTM])` with `.predict_proba(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]` (`x` shape `(batch, seq_len, input_size)`; returns `(mean_proba, std_proba)`, each shape `(batch, seq_len)`). Task 7 (demo notebook) is the only later consumer.

- [ ] **Step 1: Write the failing tests**

```python
import torch
from aidic.fault_lstm import FaultLSTM, FaultLSTMEnsemble

def _members(k, input_size=20, hidden_size=8):
    return [FaultLSTM(input_size=input_size, hidden_size=hidden_size).eval() for _ in range(k)]

def test_predict_proba_shapes_and_range():
    ensemble = FaultLSTMEnsemble(_members(3))
    x = torch.randn(2, 6, 20)
    mean, std = ensemble.predict_proba(x)
    assert mean.shape == (2, 6)
    assert std.shape == (2, 6)
    assert torch.all(mean >= 0.0) and torch.all(mean <= 1.0)

def test_single_member_std_is_zero_not_nan():
    ensemble = FaultLSTMEnsemble(_members(1))
    x = torch.randn(2, 6, 20)
    _, std = ensemble.predict_proba(x)
    assert torch.all(std == 0.0)
    assert not torch.any(torch.isnan(std))

def test_mean_equals_manual_average_of_members():
    members = _members(2)
    ensemble = FaultLSTMEnsemble(members)
    x = torch.randn(1, 4, 20)
    with torch.no_grad():
        expected = torch.stack([torch.sigmoid(m(x)) for m in members]).mean(dim=0)
    mean, _ = ensemble.predict_proba(x)
    torch.testing.assert_close(mean, expected)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_fault_lstm.py -v`
Expected: FAIL with `ImportError: cannot import name 'FaultLSTMEnsemble'` (new tests only; Task 3's 4 tests still pass)

- [ ] **Step 3: Implement `FaultLSTMEnsemble` in `src/aidic/fault_lstm.py`**

`predict_proba` runs `torch.sigmoid(member(x))` for every member under `torch.no_grad()`,
stacks on a new leading dimension, and reduces with `.mean(dim=0)` /
`.std(dim=0, unbiased=False)` — `unbiased=False` is required for the `K=1` case, since
`torch.std`'s default (`unbiased=True`) divides by `K - 1` and returns `NaN` at `K=1`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_fault_lstm.py -v`
Expected: PASS (7 tests total: Task 3's 4 + Task 4's 3)

- [ ] **Step 5: Commit**

```bash
git add src/aidic/fault_lstm.py tests/test_fault_lstm.py
git commit -m "add FaultLSTMEnsemble for averaged predictions with uncertainty"
```

---

### Task 5: SyntheticFaultDataset

**Files:**
- Create: `src/aidic/sequence_dataset.py`
- Test: `tests/test_sequence_dataset.py`

**Interfaces:**
- Consumes: `sequence_synth.make_synthetic_sequence` (Task 1), `sequence_features.featurize` (Task 2), `pipeline.process_frame` (existing, unchanged), `model.DisplacementNet` (existing, unchanged).
- Produces: `SyntheticFaultDataset(reference_paths, displacement_model, device="cpu", n_frames=30, horizon=5, patch_size=64, length=500, max_disp_px_start=2.0, max_disp_px_end=8.0, length_scale_px=60.0, fail_prob=0.5, step=16, subset=16, search=3, seed=0)`, a `torch.utils.data.Dataset` whose `__getitem__(idx) -> dict` returns `{"features": torch.Tensor shape (n_frames, 20) float32, "labels": torch.Tensor shape (n_frames,) float32}`. Task 6 (`train_fault_lstm`) constructs this directly and wraps it in a `DataLoader`.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
import torch
from aidic.model import DisplacementNet
from aidic.sequence_dataset import SyntheticFaultDataset

REFS = ["AI_DIC/Referenz 2500 oben.bmp", "AI_DIC/Referenz oben.tif"]

def _tiny_displacement_model():
    return DisplacementNet(base_channels=4, max_disp_px=5.0)

def test_dataset_length():
    ds = SyntheticFaultDataset(REFS, _tiny_displacement_model(), patch_size=64, length=4, n_frames=6)
    assert len(ds) == 4

def test_item_shapes_and_dtypes():
    ds = SyntheticFaultDataset(REFS, _tiny_displacement_model(), patch_size=64, length=4, n_frames=6)
    item = ds[0]
    assert item["features"].shape == (6, 20)
    assert item["labels"].shape == (6,)
    assert item["features"].dtype == torch.float32
    assert item["labels"].dtype == torch.float32
    assert set(torch.unique(item["labels"]).tolist()) <= {0.0, 1.0}

def test_dataset_is_deterministic_given_seed():
    ds_a = SyntheticFaultDataset(REFS, _tiny_displacement_model(), patch_size=64, length=4, n_frames=6, seed=42)
    ds_b = SyntheticFaultDataset(REFS, _tiny_displacement_model(), patch_size=64, length=4, n_frames=6, seed=42)
    torch.testing.assert_close(ds_a[2]["features"], ds_b[2]["features"])
    torch.testing.assert_close(ds_a[2]["labels"], ds_b[2]["labels"])

def test_no_failure_sequence_has_all_zero_labels(monkeypatch):
    import aidic.sequence_dataset as seq_ds_module
    real = seq_ds_module.make_synthetic_sequence

    def forced_no_failure(*args, **kwargs):
        out = real(*args, **kwargs)
        out["fail_frame"] = None
        return out

    monkeypatch.setattr(seq_ds_module, "make_synthetic_sequence", forced_no_failure)
    ds = SyntheticFaultDataset(REFS, _tiny_displacement_model(), patch_size=64, length=2, n_frames=6, horizon=5)
    assert torch.all(ds[0]["labels"] == 0.0)

def test_fail_frame_near_start_does_not_crash_and_saturates_labels(monkeypatch):
    import aidic.sequence_dataset as seq_ds_module
    real = seq_ds_module.make_synthetic_sequence

    def forced_early_failure(*args, **kwargs):
        out = real(*args, **kwargs)
        out["fail_frame"] = 0
        return out

    monkeypatch.setattr(seq_ds_module, "make_synthetic_sequence", forced_early_failure)
    ds = SyntheticFaultDataset(REFS, _tiny_displacement_model(), patch_size=64, length=2, n_frames=6, horizon=5)
    item = ds[0]  # must not raise
    assert torch.all(item["labels"] == 1.0)  # fail_frame=0, horizon=5 covers every frame 0..5
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_sequence_dataset.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'aidic.sequence_dataset'`

- [ ] **Step 3: Implement `SyntheticFaultDataset` in `src/aidic/sequence_dataset.py`**

`__init__` loads reference images via `aidic.io_utils.load_grayscale` (same as
`dataset.SyntheticDICDataset`) and stores all constructor args. `__getitem__(idx)`
seeds `rng = np.random.default_rng(self.seed + idx)`, picks one loaded reference image,
crops a `patch_size + 2 * pad` square at a random offset (`pad =
ceil(max_disp_px_end) + 8`, same formula and reason as `dataset.py`'s existing
comment), calls `make_synthetic_sequence` on that padded crop, then crops every
returned image (`reference` and each of `current_frames`) back down to the center
`patch_size` region. For each current frame in order, calls `process_frame(model,
device, reference, current_frame, step=step, subset=subset, search=search)` and
`featurize(result, prev_result)` (threading `prev_result` from the previous frame's
`result`, `None` for the first), stacking the 20-length vectors into a `(n_frames, 20)`
array. Labels: `np.where(fail_frame is None, 0.0, (np.arange(n_frames) >= fail_frame -
horizon).astype(np.float32))` — computed directly, no clamping needed since a NumPy
comparison against a frame index that's negative (`fail_frame - horizon < 0`) already
evaluates correctly (every `i >= 0` satisfies `i >= negative_number`).

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_sequence_dataset.py -v`
Expected: PASS (5 tests)

- [ ] **Step 5: Commit**

```bash
git add src/aidic/sequence_dataset.py tests/test_sequence_dataset.py
git commit -m "add SyntheticFaultDataset bridging sequence synth, pipeline, and features"
```

---

### Task 6: Training loop and CLI script

**Files:**
- Create: `src/aidic/train_fault_lstm.py`
- Create: `scripts/run_lstm_training.py`
- Test: `tests/test_train_fault_lstm.py`

**Interfaces:**
- Consumes: `SyntheticFaultDataset` (Task 5), `FaultLSTM`/`fault_loss`/`save_fault_checkpoint` (Task 3), `aidic.device.get_device` (existing, unchanged).
- Produces: `train_fault_lstm(reference_paths, displacement_model, epochs=10, batch_size=8, device="auto", checkpoint_path="checkpoints/fault_lstm.pt", dataset_length=200, n_frames=30, horizon=5, patch_size=64, hidden_size=32, num_layers=1, step=16, subset=16, search=3, pos_weight=None, lr=1e-3, seed=0) -> dict` (`{"loss": list[float], "device": str}`). No later task consumes this; `scripts/run_lstm_training.py` is its only caller and is not unit tested, matching `scripts/run_training.py`'s own untested status today.

- [ ] **Step 1: Write the failing tests**

```python
import torch
from aidic.model import DisplacementNet
from aidic.train_fault_lstm import train_fault_lstm

REFS = ["AI_DIC/Referenz 2500 oben.bmp", "AI_DIC/Referenz oben.tif"]

def test_train_smoke_runs_and_loss_is_finite_and_decreases(tmp_path):
    ckpt = tmp_path / "fault_lstm.pt"
    displacement_model = DisplacementNet(base_channels=4, max_disp_px=5.0)
    history = train_fault_lstm(
        REFS, displacement_model, epochs=3, batch_size=2, device="cpu",
        checkpoint_path=str(ckpt), dataset_length=4, n_frames=6, patch_size=64,
        hidden_size=8, step=16, subset=16, search=3,
    )
    assert all(torch.isfinite(torch.tensor(loss_val)) for loss_val in history["loss"])
    assert history["loss"][-1] <= history["loss"][0]
    assert ckpt.exists()

def test_train_saves_a_loadable_checkpoint(tmp_path):
    from aidic.fault_lstm import load_fault_checkpoint
    ckpt = tmp_path / "fault_lstm.pt"
    displacement_model = DisplacementNet(base_channels=4, max_disp_px=5.0)
    train_fault_lstm(
        REFS, displacement_model, epochs=1, batch_size=2, device="cpu",
        checkpoint_path=str(ckpt), dataset_length=2, n_frames=6, patch_size=64,
        hidden_size=8, step=16, subset=16, search=3,
    )
    loaded = load_fault_checkpoint(str(ckpt), device="cpu")
    x = torch.randn(1, 6, 20)
    loaded.eval()
    with torch.no_grad():
        loaded(x)  # must not raise
```

Note: `train_fault_lstm`'s signature above adds `step`/`subset`/`search` pass-throughs
to `SyntheticFaultDataset` beyond the spec's listed defaults, needed so tests can use
the same small, fast grid settings as every other test in this plan — add them as
keyword arguments with the same defaults `SyntheticFaultDataset` uses (`step=16,
subset=16, search=3`).

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_train_fault_lstm.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'aidic.train_fault_lstm'`

- [ ] **Step 3: Implement `train_fault_lstm` in `src/aidic/train_fault_lstm.py`, then `scripts/run_lstm_training.py`**

Mirror `train.train()`'s structure exactly: resolve `device` via `get_device`, build
`SyntheticFaultDataset(reference_paths, displacement_model, device=device, ...)`, wrap
in a `DataLoader(batch_size=batch_size, shuffle=True)`, construct
`FaultLSTM(input_size=20, hidden_size=hidden_size, num_layers=num_layers).to(device)`,
train with `torch.optim.Adam`, computing `fault_loss(model(batch["features"].to(device)),
batch["labels"].to(device), pos_weight=pos_weight)` per batch, appending each epoch's
mean loss to `history["loss"]`; call `save_fault_checkpoint` at the end. For
`scripts/run_lstm_training.py`, copy `scripts/run_training.py`'s `argparse` +
`__main__` guard structure, pointing at `train_fault_lstm` and a
`checkpoints/fault_lstm.pt` default path; it additionally needs a `--displacement-checkpoint`
argument (default `checkpoints/displacement_net.pt`) loaded via
`aidic.model.load_checkpoint` before calling `train_fault_lstm`, since the fault
dataset needs a trained `DisplacementNet` to run `process_frame` through.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_train_fault_lstm.py -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Run the full suite to confirm nothing existing broke**

Run: `pytest -q`
Expected: all previously-passing tests plus every test from Tasks 1-6 pass; count should be 70 (baseline) + 5 + 5 + 4 + 3 + 5 + 2 = 94.

- [ ] **Step 6: Commit**

```bash
git add src/aidic/train_fault_lstm.py scripts/run_lstm_training.py tests/test_train_fault_lstm.py
git commit -m "add fault LSTM training loop and CLI script"
```

---

### Task 7: Demo notebook

**Files:**
- Create: `notebooks/06_lstm_fault_prediction_demo.ipynb`

**Interfaces:**
- Consumes: every module from Tasks 1-6, plus the existing `checkpoints/displacement_net.pt` (loaded via `aidic.model.load_checkpoint`, unchanged).
- Produces: nothing later tasks depend on — this is the final, user-facing deliverable.

- [ ] **Step 1: Write the notebook**

Follow the structure of `notebooks/04_live_pipeline_demo.ipynb` / `05_new_image_pair_demo.ipynb` (load a reference image, load the trained `DisplacementNet` checkpoint, run the new pipeline, plot results). Cells, in order: (1) imports from the 6 new modules plus `aidic.model.load_checkpoint`; (2) build a small `SyntheticFaultDataset` (e.g. `length=20, n_frames=30`) using the existing shipped checkpoint as `displacement_model`; (3) call `train_fault_lstm` with modest settings (e.g. `epochs=10`) to produce one `FaultLSTM`, and repeat 3-5x with different `seed` values to build a `FaultLSTMEnsemble`; (4) pick one held-out synthetic sequence with a scheduled failure, run the ensemble's `predict_proba` on it, and plot predicted fault probability (with its std band) against frame index, marking the true `fail_frame` with a vertical line — this is the lead-time visualization the design doc's "Decisions" section is building toward.

- [ ] **Step 2: Execute the notebook end-to-end**

Run: `jupyter nbconvert --to notebook --execute --inplace notebooks/06_lstm_fault_prediction_demo.ipynb`
Expected: exits 0, no cell raises.

- [ ] **Step 3: Commit**

```bash
git add notebooks/06_lstm_fault_prediction_demo.ipynb
git commit -m "add LSTM fault prediction demo notebook"
```
