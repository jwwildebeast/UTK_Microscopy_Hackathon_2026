# Fault Precursor Signal + Polynomial Trend Ensemble Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the synthetic fault generator a real pre-failure precursor signal, and add a fast, closed-form polynomial-trend-extrapolation ensemble as a new, additive fault predictor — demonstrated against the existing LSTM ensemble in the demo notebook.

**Architecture:** Extend the crack-growth schedule in `sequence_synth.py` to start `precursor_frames` before `fail_frame`, reusing the existing `crack_growth_px` rate (no new magnitude parameter). Add a new `fault_poly.py` module built entirely on `np.polyfit`/`np.linalg.lstsq` (per-feature trend extrapolation + one linear combiner, ensembled over K closed-form fits), and a `train_fault_poly.py` training loop mirroring `train_fault_lstm.py`'s role. Update the existing demo notebook to train and plot both ensembles on the same held-out sequence.

**Tech Stack:** Python, numpy only for the new model (no torch, no new dependencies). Reuses `SyntheticFaultDataset`, `sequence_features.featurize`, and `process_frame` unchanged.

**Spec:** docs/2026-12-17-fault-precursor-and-poly-ensemble-design.md

## Global Constraints

- `precursor_frames=0` on `make_synthetic_sequence` must reproduce today's exact pixel output, byte-for-byte, regardless of any other parameter's value.
- No new dependencies — `fault_poly.py` and `train_fault_poly.py` use numpy only (`np.polyfit`, `np.linalg.lstsq`), no sklearn, no torch.
- Do not modify `fault_lstm.py`, `train_fault_lstm.py`, or `sequence_features.py`. They are additive siblings, not replaced.
- `SyntheticFaultDataset` derives `precursor_frames=self.horizon` internally when calling `make_synthetic_sequence`; it gains no new constructor parameter for this.
- All fitting is closed-form — no gradient descent, no epochs, anywhere in the new model or training code.
- `FaultPolyEnsemble.predict_proba` mirrors `FaultLSTMEnsemble.predict_proba`'s `(mean_proba, std_proba)` return shape, but takes and returns numpy arrays for one sequence at a time (no batching, no torch).
- Continue on branch `worktree-lstm-fault-prediction`; every new file is additive except `sequence_synth.py` and `sequence_dataset.py`, both already created on this branch.

## Review Focus

- A feature history shorter than `degree + 1` frames (e.g. frame 0, or `n_frames < lookback`): `fit_trend_and_extrapolate` must fall back to the last observed value, not fit an underdetermined polynomial or crash.
- A sequence with `fail_frame is None` (never fails): the training data must include these so the combiner can't just learn "late frame index = fault"; a non-failing sequence's extrapolated features should settle near a low, stable probability, not drift upward from frame-index alone.
- `precursor_frames` larger than `fail_frame` itself (e.g. `fail_frame=2`, `horizon=5`): the precursor window's start (`fail_frame - precursor_frames`) goes negative; the schedule must just mean "precursor active from frame 0 onward," not raise or index incorrectly.
- A `K=1` ensemble (single polynomial member): `predict_proba`'s `std_proba` must be exactly 0 everywhere, not `NaN`, matching the existing LSTM ensemble's `unbiased=False` handling of this case.
- A feature whose entire lookback window is constant (zero variance — e.g. confidence pinned at one value for several frames): `np.polyfit` must produce a flat-line fit (slope ~0) without a rank-deficiency warning bubbling up as a test failure or crash.

---

### Task 1: Precursor signal in the synthetic generator

**Files:**
- Modify: `src/aidic/sequence_synth.py`
- Test: `tests/test_sequence_synth.py`

**Interfaces:**
- Consumes: nothing new.
- Produces: `make_synthetic_sequence(..., precursor_frames: int = 0)` — same return shape as today (`{"reference", "current_frames", "fail_frame"}`). Later tasks' dataset wiring consumes this new parameter.

- [ ] **Step 1: Write the failing test for the reproduction invariant**

```python
def test_precursor_frames_zero_is_byte_identical_to_current_behavior():
    rng_a = np.random.default_rng(7)
    rng_b = np.random.default_rng(7)
    crop = np.random.default_rng(0).integers(0, 256, size=(96, 96)).astype(np.uint8)
    seq_a = make_synthetic_sequence(crop, rng_a, n_frames=20, fail_prob=1.0)
    seq_b = make_synthetic_sequence(crop, rng_b, n_frames=20, fail_prob=1.0, precursor_frames=0)
    for frame_a, frame_b in zip(seq_a["current_frames"], seq_b["current_frames"]):
        np.testing.assert_array_equal(frame_a, frame_b)
    assert seq_a["fail_frame"] == seq_b["fail_frame"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_sequence_synth.py::test_precursor_frames_zero_is_byte_identical_to_current_behavior -v`
Expected: FAIL with `TypeError: unexpected keyword argument 'precursor_frames'`

- [ ] **Step 3: Write the failing test for a detectable precursor**

```python
def test_precursor_frames_produces_nonzero_displacement_before_fail_frame():
    rng = np.random.default_rng(3)
    crop = np.random.default_rng(1).integers(0, 256, size=(96, 96)).astype(np.uint8)
    seq = make_synthetic_sequence(
        crop, rng, n_frames=20, fail_prob=1.0, fail_horizon_frac=(0.6, 0.6), precursor_frames=5,
    )
    fail_frame = seq["fail_frame"]
    # frame just before the precursor window starts: identical to a frame with no crack at all
    rng_no_crack = np.random.default_rng(3)
    seq_no_crack = make_synthetic_sequence(
        crop, rng_no_crack, n_frames=20, fail_prob=0.0, fail_horizon_frac=(0.6, 0.6), precursor_frames=5,
    )
    before_window = fail_frame - 5 - 1
    np.testing.assert_array_equal(
        seq["current_frames"][before_window], seq_no_crack["current_frames"][before_window]
    )
    # inside the precursor window, the frame differs from the no-crack control
    assert not np.array_equal(seq["current_frames"][fail_frame - 1], seq_no_crack["current_frames"][fail_frame - 1])
```

- [ ] **Step 4: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_sequence_synth.py::test_precursor_frames_produces_nonzero_displacement_before_fail_frame -v`
Expected: FAIL (either `TypeError`, or the "differs from control" assertion, since no precursor exists yet)

- [ ] **Step 5: Implement the new schedule in `make_synthetic_sequence`**

Replace the existing `if fail_frame is not None and i >= fail_frame:` block with:

```python
k = i - fail_frame if fail_frame is not None else None
if k is not None and k >= -precursor_frames:
    jump_px = crack_growth_px * (k + precursor_frames + 1)
    u = u + jump_px * crack_step * np.cos(crack_angle)
    v = v + jump_px * crack_step * np.sin(crack_angle)
```

Add `precursor_frames: int = 0` to the function signature, after `crack_region`.

- [ ] **Step 6: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_sequence_synth.py -v`
Expected: PASS (all tests in the file, including the two new ones and every pre-existing one)

- [ ] **Step 7: Commit**

```bash
git add src/aidic/sequence_synth.py tests/test_sequence_synth.py
git commit -m "add precursor_frames to extend crack growth before fail_frame"
```

---

### Task 2: Wire the precursor into `SyntheticFaultDataset`

**Files:**
- Modify: `src/aidic/sequence_dataset.py`
- Test: `tests/test_sequence_dataset.py`

**Interfaces:**
- Consumes: `make_synthetic_sequence(..., precursor_frames=...)` from Task 1.
- Produces: no change to `SyntheticFaultDataset`'s public constructor signature or `__getitem__`'s return shape. Later tasks consume `SyntheticFaultDataset` exactly as before.

- [ ] **Step 1: Write the failing test**

```python
def test_dataset_passes_horizon_as_precursor_frames(monkeypatch):
    import aidic.sequence_dataset as seq_ds_module
    real = seq_ds_module.make_synthetic_sequence
    calls = []

    def spy(*args, **kwargs):
        calls.append(kwargs.get("precursor_frames"))
        return real(*args, **kwargs)

    monkeypatch.setattr(seq_ds_module, "make_synthetic_sequence", spy)
    ds = SyntheticFaultDataset(REFS, _tiny_displacement_model(), n_frames=10, horizon=4, patch_size=32, length=1, seed=0)
    ds[0]
    assert calls == [4]
```

(Matches this file's existing `REFS`/`_tiny_displacement_model` fixtures and the exact local-import monkeypatch-spy pattern already used in `test_dataset_constrains_crack_to_the_analyzed_patch` — the module is imported locally inside the test, not at file scope.)

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_sequence_dataset.py::test_dataset_passes_horizon_as_precursor_frames -v`
Expected: FAIL — `calls == [None]` (no `precursor_frames` kwarg passed yet)

- [ ] **Step 3: Pass `precursor_frames=self.horizon` in the `make_synthetic_sequence` call**

In `__getitem__`, add `precursor_frames=self.horizon` to the existing `make_synthetic_sequence(...)` call.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_sequence_dataset.py -v`
Expected: PASS (all tests in the file)

- [ ] **Step 5: Commit**

```bash
git add src/aidic/sequence_dataset.py tests/test_sequence_dataset.py
git commit -m "wire horizon as the precursor window in SyntheticFaultDataset"
```

---

### Task 3: Polynomial trend extrapolation model (`fault_poly.py`)

**Files:**
- Create: `src/aidic/fault_poly.py`
- Test: `tests/test_fault_poly.py`

**Interfaces:**
- Consumes: nothing from other tasks (pure numpy; operates on `(n_frames, 20)` feature arrays and `(n_frames,)` label arrays, matching what `SyntheticFaultDataset.__getitem__` already returns, converted to numpy).
- Produces: `fit_trend_and_extrapolate(history: np.ndarray, horizon: int, degree: int = 2) -> float`; `extrapolate_features(feature_history: np.ndarray, horizon: int, lookback: int = 10, degree: int = 2) -> np.ndarray` shape `(20,)`; `FaultPolyModel` with `.weights: np.ndarray` shape `(21,)` and `.predict_proba_sequence(features: np.ndarray, horizon: int, lookback: int = 10, degree: int = 2) -> np.ndarray` shape `(n_frames,)`; `FaultPolyEnsemble(members: list[FaultPolyModel])` with `.predict_proba(features, horizon, lookback=10, degree=2) -> tuple[np.ndarray, np.ndarray]`. Task 4 consumes all of these by name.

- [ ] **Step 1: Write the failing tests for `fit_trend_and_extrapolate`**

```python
def test_fit_trend_and_extrapolate_exact_on_perfectly_linear_history():
    history = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    result = fit_trend_and_extrapolate(history, horizon=3, degree=2)
    assert result == pytest.approx(8.0)  # linear trend continues: 5.0 + 3*1.0

def test_fit_trend_and_extrapolate_falls_back_on_short_history():
    history = np.array([2.0, 7.0])  # degree=2 needs >= 3 points
    result = fit_trend_and_extrapolate(history, horizon=5, degree=2)
    assert result == pytest.approx(7.0)  # last observed value, unchanged
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_fault_poly.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'aidic.fault_poly'`

- [ ] **Step 3: Implement `fit_trend_and_extrapolate`**

Use `np.polyfit(np.arange(len(history)), history, deg=degree)` then `np.polyval` at `len(history) - 1 + horizon`, when `len(history) >= degree + 1`; otherwise return `history[-1]`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_fault_poly.py -v`
Expected: PASS (both `fit_trend_and_extrapolate` tests)

- [ ] **Step 5: Write the failing test for `extrapolate_features`**

```python
def test_extrapolate_features_shape_and_per_column_independence():
    feature_history = np.zeros((6, 20), dtype=np.float32)
    feature_history[:, 0] = [1, 2, 3, 4, 5, 6]  # linear trend in column 0
    # every other column stays 0
    result = extrapolate_features(feature_history, horizon=2, lookback=10, degree=2)
    assert result.shape == (20,)
    assert result[0] == pytest.approx(8.0)
    assert np.allclose(result[1:], 0.0)
```

- [ ] **Step 6: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_fault_poly.py::test_extrapolate_features_shape_and_per_column_independence -v`
Expected: FAIL with `NameError` / `ModuleNotFoundError`

- [ ] **Step 7: Implement `extrapolate_features`**

For each of the 20 columns, slice the last `min(lookback, len(feature_history))` rows and call `fit_trend_and_extrapolate`; stack into a `(20,)` array.

- [ ] **Step 8: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_fault_poly.py -v`
Expected: PASS (all tests so far)

- [ ] **Step 9: Write the failing tests for `FaultPolyModel` and `FaultPolyEnsemble`**

```python
def test_fault_poly_model_predict_proba_sequence_shape_and_range():
    model = FaultPolyModel(weights=np.zeros(21, dtype=np.float32))
    features = np.random.default_rng(0).normal(size=(15, 20)).astype(np.float32)
    proba = model.predict_proba_sequence(features, horizon=5)
    assert proba.shape == (15,)
    assert np.all((proba >= 0) & (proba <= 1))

def test_fault_poly_ensemble_mean_and_std_shapes():
    models = [FaultPolyModel(weights=np.random.default_rng(i).normal(size=21).astype(np.float32)) for i in range(3)]
    ensemble = FaultPolyEnsemble(models)
    features = np.random.default_rng(0).normal(size=(10, 20)).astype(np.float32)
    mean_proba, std_proba = ensemble.predict_proba(features, horizon=5)
    assert mean_proba.shape == (10,)
    assert std_proba.shape == (10,)

def test_fault_poly_ensemble_std_is_zero_at_k_equals_one():
    model = FaultPolyModel(weights=np.zeros(21, dtype=np.float32))
    ensemble = FaultPolyEnsemble([model])
    features = np.random.default_rng(0).normal(size=(10, 20)).astype(np.float32)
    _, std_proba = ensemble.predict_proba(features, horizon=5)
    assert np.all(std_proba == 0.0)
```

- [ ] **Step 10: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_fault_poly.py -v`
Expected: FAIL with `NameError` / `ModuleNotFoundError` (classes not defined yet)

- [ ] **Step 11: Implement `FaultPolyModel` and `FaultPolyEnsemble`**

`FaultPolyModel.__init__(self, weights: np.ndarray)` stores `self.weights`. `predict_proba_sequence` calls `extrapolate_features` per frame `i` using `features[: i + 1]`, prepends a `1.0` bias term, dots with `self.weights`, and clips to `[0, 1]` with `np.clip`. `FaultPolyEnsemble.__init__(self, members: list[FaultPolyModel])` stores `self.members`; `predict_proba` stacks each member's `predict_proba_sequence` output and returns `(mean, std)` via `.mean(axis=0)` / `.std(axis=0)` (numpy's `std` defaults to population std, matching the LSTM ensemble's `unbiased=False`).

- [ ] **Step 12: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_fault_poly.py -v`
Expected: PASS (all tests in the file)

- [ ] **Step 13: Commit**

```bash
git add src/aidic/fault_poly.py tests/test_fault_poly.py
git commit -m "add closed-form polynomial trend extrapolation model and ensemble"
```

---

### Task 4: Training loop (`train_fault_poly.py`)

**Files:**
- Create: `src/aidic/train_fault_poly.py`
- Test: `tests/test_train_fault_poly.py`

**Interfaces:**
- Consumes: `FaultPolyModel`, `FaultPolyEnsemble`, `extrapolate_features` (Task 3); `SyntheticFaultDataset` (existing, with Task 2's wiring).
- Produces: `train_fault_poly_member(sequences: list[tuple[np.ndarray, np.ndarray]], horizon: int, lookback: int = 10, degree: int = 2) -> FaultPolyModel`; `train_fault_poly_ensemble(reference_paths: list[str], displacement_model, K: int = 4, dataset_length: int = 24, seed: int = 0, horizon: int = 5, lookback: int = 10, degree: int = 2, n_frames: int = 20, patch_size: int = 128, step: int = 16, subset: int = 32, search: int = 12) -> FaultPolyEnsemble`. Task 5's notebook consumes `train_fault_poly_ensemble` and `FaultPolyEnsemble.predict_proba` by name.

- [ ] **Step 1: Write the failing test for `train_fault_poly_member` on a toy, perfectly learnable case**

```python
def test_train_fault_poly_member_fits_a_toy_linear_signal():
    rng = np.random.default_rng(0)
    sequences = []
    for _ in range(20):
        n_frames = 15
        features = np.zeros((n_frames, 20), dtype=np.float32)
        ramps_up = rng.random() < 0.5
        if ramps_up:
            features[:, 6] = np.linspace(0, 5, n_frames)  # mean_von_mises ramps up
            labels = (np.arange(n_frames) >= n_frames - 5).astype(np.float32)
        else:
            labels = np.zeros(n_frames, dtype=np.float32)
        sequences.append((features, labels))

    model = train_fault_poly_member(sequences, horizon=5, lookback=10, degree=2)
    test_features = np.zeros((15, 20), dtype=np.float32)
    test_features[:, 6] = np.linspace(0, 5, 15)
    proba = model.predict_proba_sequence(test_features, horizon=5, lookback=10, degree=2)
    assert proba[-1] > 0.5  # learned: rising mean_von_mises predicts the positive label
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_train_fault_poly.py::test_train_fault_poly_member_fits_a_toy_linear_signal -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'aidic.train_fault_poly'`

- [ ] **Step 3: Implement `train_fault_poly_member`**

For each sequence, for each frame `i`, compute `extrapolate_features(features[: i + 1], horizon, lookback, degree)`, prepend a bias column of `1.0`, and stack across all sequences and frames into one design matrix `X` and target vector `y` (the labels). Solve `np.linalg.lstsq(X, y, rcond=None)` for the weight vector; return `FaultPolyModel(weights=...)`.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_train_fault_poly.py -v`
Expected: PASS

- [ ] **Step 5: Write the failing test for `train_fault_poly_ensemble`'s reproducibility**

```python
def test_train_fault_poly_ensemble_is_reproducible_given_seed():
    model = _tiny_displacement_model()
    ensemble_a = train_fault_poly_ensemble(REFS, model, K=2, dataset_length=4, seed=0, n_frames=10, patch_size=32, step=8, subset=16, search=6)
    ensemble_b = train_fault_poly_ensemble(REFS, model, K=2, dataset_length=4, seed=0, n_frames=10, patch_size=32, step=8, subset=16, search=6)
    for member_a, member_b in zip(ensemble_a.members, ensemble_b.members):
        np.testing.assert_array_equal(member_a.weights, member_b.weights)
```

(Share one `model` instance between both calls — the same pattern already required to avoid the confound found during the LSTM branch's own determinism tests.)

- [ ] **Step 6: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_train_fault_poly.py::test_train_fault_poly_ensemble_is_reproducible_given_seed -v`
Expected: FAIL with `ModuleNotFoundError` (function not implemented yet)

- [ ] **Step 7: Implement `train_fault_poly_ensemble`**

For `k` in `range(K)`: build a `SyntheticFaultDataset(reference_paths, displacement_model, device="cpu", n_frames=n_frames, horizon=horizon, patch_size=patch_size, length=dataset_length, step=step, subset=subset, search=search, seed=seed + k * 10_000)` (same seed-spacing fix already applied to the LSTM notebook, for the same reason); materialize every item's `(features.numpy(), labels.numpy())` into a list; call `train_fault_poly_member` on that list. Collect the `K` resulting `FaultPolyModel`s into a `FaultPolyEnsemble`.

- [ ] **Step 8: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_train_fault_poly.py -v`
Expected: PASS (all tests in the file)

- [ ] **Step 9: Commit**

```bash
git add src/aidic/train_fault_poly.py tests/test_train_fault_poly.py
git commit -m "add closed-form training loop for the polynomial fault ensemble"
```

---

### Task 5: Demo notebook comparison

**Files:**
- Modify: `notebooks/06_lstm_fault_prediction_demo.ipynb`

**Interfaces:**
- Consumes: `train_fault_poly_ensemble`, `FaultPolyEnsemble.predict_proba` (Task 4).
- Produces: nothing further (final task).

- [ ] **Step 1: Add a new section after the existing LSTM training/eval cells**

Train the polynomial ensemble: `poly_ensemble = train_fault_poly_ensemble(REFS, displacement_model, K=4, dataset_length=24, seed=0, horizon=HORIZON, n_frames=N_FRAMES, patch_size=PATCH_SIZE, step=16, subset=SUBSET, search=SEARCH)`, timed with `time.perf_counter()` around the call, printed alongside the LSTM's own training time for direct comparison.

- [ ] **Step 2: Evaluate on the same held-out sequence and extend the existing plot**

Call `poly_mean, poly_std = poly_ensemble.predict_proba(eval_item["features"].numpy(), horizon=HORIZON)` on the same `eval_item` already used for the LSTM plot, and add its curve (with a `+/-1 std` band, same style as the LSTM's) to the existing lead-time plot — same `frames`/`true_labels`/`fail_frame` axis, so both ensembles' predictions are directly comparable on one figure.

- [ ] **Step 3: Execute the notebook end-to-end**

Run: `.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/06_lstm_fault_prediction_demo.ipynb`
Expected: exit 0, no error outputs; inspect the executed notebook's JSON to confirm both the LSTM and polynomial curves are present in the final plot's output and the polynomial training time printed is well under the LSTM's.

- [ ] **Step 4: Commit**

```bash
git add notebooks/06_lstm_fault_prediction_demo.ipynb
git commit -m "add polynomial ensemble comparison to the fault prediction demo notebook"
```

---

## Final Checks

- [ ] Run the full suite: `.venv/bin/pytest -q`. Expected: all tests pass (98 pre-existing + new tests from Tasks 1-4).
- [ ] Confirm `git diff` for `sequence_synth.py` and `sequence_dataset.py` touches only the lines described in Tasks 1-2 — no unrelated changes.
