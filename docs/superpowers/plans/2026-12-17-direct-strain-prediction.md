# Direct Strain Prediction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give `DisplacementNet` an opt-in mode where it predicts strain (exx, eyy, exy) directly alongside displacement (u, v) in one forward pass, trained against exact synthetic ground truth, with the pipeline and benchmark able to report direct-vs-classically-derived strain accuracy side by side.

**Architecture:** Extend the existing U-Net's final `1x1` conv from 2 to 5 output channels behind a `predict_strain` flag (shared encoder/decoder, no new architecture family); thread exact synthetic ground-truth strain through `synth.py` → `dataset.py` → `train.py`; let `pipeline.py` and `benchmark.py` choose between the network's own strain channels ("direct") and the existing gradient-of-(u,v) derivation ("derived"). Every new parameter defaults to reproducing today's behavior exactly.

**Tech Stack:** Python, PyTorch, NumPy, pytest.

**Spec:** `docs/superpowers/specs/2026-12-17-direct-strain-prediction-design.md`

## Global Constraints

- Ground-truth strain for training/benchmarking is computed once from the exact synthetic (u, v) field at generation time (`aidic.synth.make_synthetic_pair`), never recomputed from a model's own prediction.
- `displacement_to_strain` stays scale-invariant: no new code path rescales strain by `pixel_size`.
- Existing checkpoints (2-channel output, no `predict_strain` key) and all existing tests must keep passing unmodified; every new parameter defaults to `predict_strain=False` / `strain_source="derived"`, reproducing today's exact numeric output.
- No learned confidence head and no learned principal/von Mises strains — those stay deterministic, computed from whichever strain source (direct or derived) is selected.

## Review Focus

- Loading an old checkpoint (no `predict_strain` key, 2-channel `out_conv`) must not crash and must reproduce today's single-tensor forward exactly — Task 1.
- `process_frame(..., strain_source="direct")` on a model not built with `predict_strain=True` must raise a clear error, not crash on an unpacking a plain tensor as a tuple — Task 5.
- The default of every new parameter must reproduce today's numeric output exactly, not just approximately — Task 1 (model) and Task 5 (pipeline), each with an explicit equivalence assertion.
- `run_benchmark` on a plain (non-strain) model must not gain a spurious `"strain"` key or otherwise change its existing return shape — Task 6.
- The dataset's new `"strain"` tensor must carry the exact dtype/shape contract (`float32`, `(3, H, W)`) that `DataLoader` batching and the training loop depend on, same as `u`/`v` today — Task 3.

---

### Task 1: Model support for `predict_strain` + combined loss

**Files:**
- Modify: `src/aidic/model.py`
- Test: `tests/test_model.py`

**Interfaces:**
- Produces: `DisplacementNet(in_channels=2, base_channels=16, max_disp_px=50.0, predict_strain=False)` with new `model.predict_strain: bool` attribute. `forward(x) -> Tensor` of shape `(B, 2, H, W)` when `predict_strain=False` (unchanged from today). `forward(x) -> tuple[Tensor, Tensor]` — `(B, 2, H, W)` displacement, `(B, 3, H, W)` strain (unbounded, no `tanh`) — when `predict_strain=True`.
- Produces: `load_checkpoint(checkpoint_path, device="auto")` reads an optional `"predict_strain"` key from the checkpoint dict, defaulting to `False`, and passes it to the constructor.
- Produces: `displacement_strain_loss(pred_disp: Tensor, pred_strain: Tensor, target_disp: Tensor, target_strain: Tensor, strain_weight: float = 1.0, smoothness_weight: float = 0.1) -> Tensor`.

- [ ] **Step 1: Write the failing tests**

```python
def test_predict_strain_output_shapes():
    model = DisplacementNet(base_channels=4, predict_strain=True)
    x = torch.rand(2, 2, 64, 64)
    disp, strain = model(x)
    assert disp.shape == (2, 2, 64, 64)
    assert strain.shape == (2, 3, 64, 64)

def test_predict_strain_disp_bounded_strain_unbounded():
    model = DisplacementNet(max_disp_px=20.0, predict_strain=True)
    with torch.no_grad():
        model.out_conv.weight.fill_(1e3)
        model.out_conv.bias.fill_(1e3)
    x = torch.rand(1, 2, 64, 64)
    disp, strain = model(x)
    assert torch.all(disp.abs() <= 20.0 + 1e-4)
    assert torch.isfinite(strain).all()
    assert strain.abs().max() > 20.0  # not squashed like displacement

def test_load_checkpoint_defaults_predict_strain_false_for_old_checkpoint(tmp_path):
    model = DisplacementNet(max_disp_px=17.0, base_channels=8)
    ckpt_path = tmp_path / "model.pt"
    torch.save(
        {"model_state_dict": model.state_dict(), "max_disp_px": 17.0, "base_channels": 8},
        ckpt_path,
    )
    loaded = load_checkpoint(ckpt_path, device="cpu")
    assert loaded.predict_strain is False
    x = torch.rand(1, 2, 32, 32)
    assert torch.allclose(loaded(x), model(x))

def test_load_checkpoint_restores_predict_strain_true(tmp_path):
    model = DisplacementNet(max_disp_px=17.0, base_channels=8, predict_strain=True)
    ckpt_path = tmp_path / "model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(), "max_disp_px": 17.0,
            "base_channels": 8, "predict_strain": True,
        },
        ckpt_path,
    )
    loaded = load_checkpoint(ckpt_path, device="cpu")
    assert loaded.predict_strain is True
    disp, strain = loaded(torch.rand(1, 2, 32, 32))
    assert disp.shape == (1, 2, 32, 32) and strain.shape == (1, 3, 32, 32)

def test_displacement_strain_loss_near_zero_when_pred_equals_target():
    disp = torch.zeros(1, 2, 16, 16)
    strain = torch.zeros(1, 3, 16, 16)
    loss = displacement_strain_loss(disp, strain, disp, strain)
    assert loss.item() < 1e-6

def test_displacement_strain_loss_isolates_strain_term_via_weight():
    disp = torch.zeros(1, 2, 8, 8)
    target_strain = torch.zeros(1, 3, 8, 8)
    pred_strain = torch.ones(1, 3, 8, 8)
    zero_weighted = displacement_strain_loss(disp, pred_strain, disp, target_strain, strain_weight=0.0)
    full_weighted = displacement_strain_loss(disp, pred_strain, disp, target_strain, strain_weight=1.0)
    assert zero_weighted.item() < 1e-6
    assert full_weighted.item() > 0.5
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_model.py -v`
Expected: the six new tests FAIL (`TypeError`/`AttributeError` — no `predict_strain` kwarg, no `displacement_strain_loss`).

- [ ] **Step 3: Implement in `src/aidic/model.py`**

- `DisplacementNet.__init__` gains `predict_strain: bool = False`, stores `self.predict_strain = predict_strain`, and sets `self.out_conv = nn.Conv2d(b, 5 if predict_strain else 2, kernel_size=1)`.
- `forward`: compute `raw = self.out_conv(y0)`; when `self.predict_strain`, return `(self.max_disp_px * torch.tanh(raw[:, :2]), raw[:, 2:])`; otherwise return `self.max_disp_px * torch.tanh(raw)` as today.
- `load_checkpoint`: pass `predict_strain=checkpoint.get("predict_strain", False)` into the `DisplacementNet(...)` constructor call.
- `displacement_strain_loss(pred_disp, pred_strain, target_disp, target_strain, strain_weight=1.0, smoothness_weight=0.1)`: `disp_term = displacement_loss(pred_disp, target_disp, smoothness_weight)`; `strain_term = torch.mean(torch.abs(pred_strain - target_strain))`; return `disp_term + strain_weight * strain_term`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_model.py -v`
Expected: all tests (existing + new) PASS.

- [ ] **Step 5: Commit**

```bash
git add src/aidic/model.py tests/test_model.py
git commit -m "feat: add predict_strain mode and combined loss to DisplacementNet"
```

---

### Task 2: Synthetic ground-truth strain

**Files:**
- Modify: `src/aidic/synth.py`
- Test: `tests/test_synth.py`

**Interfaces:**
- Consumes: `displacement_to_strain(u, v) -> dict[str, np.ndarray]` from `aidic.strain` (existing, unchanged signature).
- Produces: `make_synthetic_pair(...)` return dict gains `"exx"`, `"eyy"`, `"exy"` keys (`np.float32`, same shape as `u`/`v`), computed via `displacement_to_strain` on the same (post shear-band/crack-injection) `u, v` field used to warp the image — before cropping, so Task 3 can crop it identically to `u`/`v`.

- [ ] **Step 1: Write the failing test**

```python
def test_make_synthetic_pair_includes_strain_keys_matching_displacement_to_strain():
    from aidic.strain import displacement_to_strain
    crop = np.random.default_rng(4).random((128, 128)).astype(np.float32)
    rng = np.random.default_rng(5)
    sample = make_synthetic_pair(crop, rng)
    expected = displacement_to_strain(sample["u"], sample["v"])
    for key in ("exx", "eyy", "exy"):
        assert sample[key].shape == (128, 128)
        assert sample[key].dtype == np.float32
        assert np.allclose(sample[key], expected[key])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_synth.py::test_make_synthetic_pair_includes_strain_keys_matching_displacement_to_strain -v`
Expected: FAIL with `KeyError: 'exx'`.

- [ ] **Step 3: Implement in `src/aidic/synth.py`**

Import `displacement_to_strain` from `aidic.strain`. In `make_synthetic_pair`, after `u, v` are finalized (post `inject_shear_band`/`inject_crack`, same field used for `warp_image`), compute `strain = displacement_to_strain(u, v)` and add `strain["exx"].astype(np.float32)`, `strain["eyy"].astype(np.float32)`, `strain["exy"].astype(np.float32)` to the returned dict under those same keys.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_synth.py -v`
Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/aidic/synth.py tests/test_synth.py
git commit -m "feat: compute exact ground-truth strain in make_synthetic_pair"
```

---

### Task 3: Dataset strain tensor

**Files:**
- Modify: `src/aidic/dataset.py`
- Test: `tests/test_dataset.py`

**Interfaces:**
- Consumes: `make_synthetic_pair(...)` now also returning `"exx"`, `"eyy"`, `"exy"` (Task 2).
- Produces: `SyntheticDICDataset.__getitem__` return dict gains `"strain": torch.Tensor` of shape `(3, H, W)`, dtype `float32`, channel order `[exx, eyy, exy]`, cropped with the same `[pad : pad + ps, pad : pad + ps]` slice already used for `u`/`v`.

- [ ] **Step 1: Write the failing tests**

```python
def test_dataset_item_includes_strain_tensor_with_correct_shape_and_dtype():
    ds = SyntheticDICDataset(REFS, patch_size=64, length=10)
    item = ds[0]
    assert item["strain"].shape == (3, 64, 64)
    assert item["strain"].dtype == torch.float32

def test_dataset_strain_is_deterministic_given_seed():
    ds_a = SyntheticDICDataset(REFS, patch_size=64, length=10, seed=42)
    ds_b = SyntheticDICDataset(REFS, patch_size=64, length=10, seed=42)
    assert torch.allclose(ds_a[3]["strain"], ds_b[3]["strain"])
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_dataset.py -v`
Expected: the two new tests FAIL with `KeyError: 'strain'`.

- [ ] **Step 3: Implement in `src/aidic/dataset.py`**

In `__getitem__`, after cropping `u`/`v` from `sample`, stack and crop the strain channels the same way: `exx = sample["exx"][pad : pad + ps, pad : pad + ps]` (same for `eyy`, `exy`), then add `"strain": torch.from_numpy(np.stack([exx, eyy, exy])).float()` to the returned dict.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_dataset.py -v`
Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/aidic/dataset.py tests/test_dataset.py
git commit -m "feat: thread ground-truth strain tensor through SyntheticDICDataset"
```

---

### Task 4: Training with `predict_strain`

**Files:**
- Modify: `src/aidic/train.py`
- Test: `tests/test_train.py`

**Interfaces:**
- Consumes: `DisplacementNet(..., predict_strain=...)` and `displacement_strain_loss(...)` (Task 1); dataset item key `"strain"` (Task 3).
- Produces: `train(..., predict_strain: bool = False, strain_weight: float = 1.0)`. Saved checkpoint dict gains a `"predict_strain": predict_strain` key (in addition to today's `model_state_dict`, `max_disp_px`, `base_channels`).

- [ ] **Step 1: Write the failing tests**

```python
def test_train_predict_strain_smoke_runs_and_loss_decreases(tmp_path):
    ckpt = tmp_path / "model.pt"
    history = train(
        reference_paths=REFS, epochs=2, batch_size=4, patch_size=64,
        dataset_length=16, device="cpu", checkpoint_path=str(ckpt),
        predict_strain=True,
    )
    assert history["loss"][-1] < history["loss"][0]
    saved = torch.load(ckpt, map_location="cpu")
    assert saved["predict_strain"] is True

def test_train_default_checkpoint_has_predict_strain_false(tmp_path):
    ckpt = tmp_path / "model.pt"
    train(
        reference_paths=REFS, epochs=1, batch_size=4, patch_size=64,
        dataset_length=8, device="cpu", checkpoint_path=str(ckpt),
    )
    saved = torch.load(ckpt, map_location="cpu")
    assert saved["predict_strain"] is False
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_train.py -v`
Expected: the two new tests FAIL (`TypeError: train() got an unexpected keyword argument 'predict_strain'`, then `KeyError: 'predict_strain'`).

- [ ] **Step 3: Implement in `src/aidic/train.py`**

- `train(...)` gains `predict_strain: bool = False, strain_weight: float = 1.0`.
- Build `model = DisplacementNet(max_disp_px=max_disp_px, predict_strain=predict_strain).to(device)`.
- In the batch loop: `target_disp = torch.stack([batch["u"], batch["v"]], dim=1).to(device, non_blocking=non_blocking)`; when `predict_strain`, also move `target_strain = batch["strain"].to(device, non_blocking=non_blocking)`, unpack `pred_disp, pred_strain = model(inputs)`, and compute `loss = displacement_strain_loss(pred_disp, pred_strain, target_disp, target_strain, strain_weight=strain_weight)`; otherwise keep today's `pred = model(inputs)` / `displacement_loss(pred, target_disp)` path.
- Add `"predict_strain": predict_strain` to the saved checkpoint dict.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_train.py -v`
Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/aidic/train.py tests/test_train.py
git commit -m "feat: train DisplacementNet in predict_strain mode with combined loss"
```

---

### Task 5: Pipeline `strain_source` selection

**Files:**
- Modify: `src/aidic/pipeline.py`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `model.predict_strain` attribute and tuple forward output when `True` (Task 1).
- Produces: `process_frame(..., strain_source: str = "derived")`. Raises `ValueError` when `strain_source == "direct"` and `model.predict_strain` is not `True`. `run_live_pipeline(..., strain_source: str = "derived")` forwards the parameter to each `process_frame` call, same as `step`/`subset`/`search` today.

- [ ] **Step 1: Write the failing tests**

```python
def test_process_frame_default_strain_source_is_derived_for_strain_model():
    from aidic.strain import displacement_to_strain
    torch.manual_seed(0)
    model = DisplacementNet(base_channels=4, max_disp_px=5.0, predict_strain=True)
    ref, cur = _tiny_images()
    result = process_frame(model, "cpu", ref, cur, step=16, subset=16, search=3)
    expected = displacement_to_strain(result["u"], result["v"])
    assert np.allclose(result["strain"]["exx"], expected["exx"])

def test_process_frame_direct_strain_uses_model_strain_channels():
    torch.manual_seed(0)
    model = DisplacementNet(base_channels=4, max_disp_px=5.0, predict_strain=True)
    ref, cur = _tiny_images()
    direct = process_frame(model, "cpu", ref, cur, step=16, subset=16, search=3, strain_source="direct")
    derived = process_frame(model, "cpu", ref, cur, step=16, subset=16, search=3, strain_source="derived")
    assert direct["strain"]["exx"].shape == ref.shape
    assert not np.allclose(direct["strain"]["exx"], derived["strain"]["exx"])

def test_process_frame_direct_strain_raises_for_non_strain_model():
    model = _tiny_model()
    ref, cur = _tiny_images()
    try:
        process_frame(model, "cpu", ref, cur, step=16, subset=16, search=3, strain_source="direct")
        assert False, "expected ValueError"
    except ValueError:
        pass
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_pipeline.py -v`
Expected: `TypeError` (unexpected `strain_source` kwarg) or crashes unpacking a plain tensor as a tuple.

- [ ] **Step 3: Implement in `src/aidic/pipeline.py`**

- `process_frame` gains `strain_source: str = "derived"`.
- `is_strain_model = getattr(model, "predict_strain", False)`.
- If `strain_source == "direct" and not is_strain_model`: `raise ValueError("strain_source='direct' requires a model built with predict_strain=True")` before running the forward pass.
- After `with torch.no_grad(): out = model(inputs)`: if `is_strain_model`, `pred_disp, pred_strain = out`; else `pred_disp = out`. Use `pred_disp` for `u`, `v` exactly as `pred` is used today.
- Strain selection: if `is_strain_model and strain_source == "direct"`, build `strain = {"exx": pred_strain[0, 0].cpu().numpy(), "eyy": pred_strain[0, 1].cpu().numpy(), "exy": pred_strain[0, 2].cpu().numpy()}`; otherwise keep today's `strain = displacement_to_strain(u, v)`.
- `run_live_pipeline` gains `strain_source: str = "derived"` and passes it through its `process_frame(...)` call.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_pipeline.py -v`
Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/aidic/pipeline.py tests/test_pipeline.py
git commit -m "feat: let pipeline choose direct vs derived strain per frame"
```

---

### Task 6: Benchmark direct-vs-derived strain error

**Files:**
- Modify: `src/aidic/benchmark.py`
- Test: `tests/test_benchmark.py`

**Interfaces:**
- Consumes: `model.predict_strain`, dataset `"strain"` ground truth (Task 3), `aidic.metrics.rmse` (existing, unchanged).
- Produces: `run_benchmark(...)` return dict gains a `"strain"` key — `{"direct_rmse": float, "derived_rmse": float}` — only when `model.predict_strain` is `True`. For a non-strain model, the return dict is unchanged (no `"strain"` key).

- [ ] **Step 1: Write the failing tests**

```python
def test_run_benchmark_reports_strain_error_for_strain_model():
    model = DisplacementNet(base_channels=8, predict_strain=True)
    result = run_benchmark(model, REFS, n_samples=4, patch_size=64, device="cpu")
    assert "strain" in result
    assert result["strain"]["direct_rmse"] >= 0.0
    assert result["strain"]["derived_rmse"] >= 0.0

def test_run_benchmark_omits_strain_key_for_non_strain_model():
    model = DisplacementNet(base_channels=8)
    result = run_benchmark(model, REFS, n_samples=4, patch_size=64, device="cpu")
    assert "strain" not in result
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_benchmark.py -v`
Expected: `test_run_benchmark_reports_strain_error_for_strain_model` FAILS (`AssertionError`, no `"strain"` key, or a crash unpacking the tuple forward output).

- [ ] **Step 3: Implement in `src/aidic/benchmark.py`**

Import `displacement_to_strain` from `aidic.strain` and `rmse` from `aidic.metrics`. `is_strain_model = getattr(model, "predict_strain", False)`. Add `direct_strain_errors, derived_strain_errors = [], []` alongside the existing accumulator lists. In the per-sample loop, after `pred, pred_ms = timed(_forward_synced, model, inputs, device)`: if `is_strain_model`, unpack `pred_disp, pred_strain = pred` and use `pred_disp` where `pred` is used today for `pred_u`/`pred_v`; then compute `gt_strain = sample["strain"].numpy()` (channels `[exx, eyy, exy]`), `derived = displacement_to_strain(pred_u, pred_v)`, and append the mean of the three components' `rmse(...)` to `direct_strain_errors` (comparing `pred_strain[0]` channels to `gt_strain`) and `derived_strain_errors` (comparing `derived` to `gt_strain`) respectively. After the loop, when `is_strain_model`, add `result["strain"] = {"direct_rmse": float(np.mean(direct_strain_errors)), "derived_rmse": float(np.mean(derived_strain_errors))}` to the returned dict.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_benchmark.py -v`
Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/aidic/benchmark.py tests/test_benchmark.py
git commit -m "feat: report direct-vs-derived strain error in run_benchmark"
```

---

### Task 7: Notebook comparison cells

**Files:**
- Modify: `notebooks/03_benchmark_and_demo.ipynb`

**Interfaces:**
- Consumes: `aidic.train.train(..., predict_strain=True)` and `aidic.benchmark.run_benchmark(...)`'s new `"strain"` key (Tasks 4, 6).
- Produces: no new Python interface — a notebook section a reader can run top-to-bottom.

- [ ] **Step 1: Add a training cell for a `predict_strain=True` model**

After the existing displacement-only training/benchmark section, add a markdown cell explaining the comparison, then a code cell calling `aidic.train.train(reference_paths=REFS, predict_strain=True, ...)` with the same small epoch/sample counts already used elsewhere in the notebook for demo speed, saving to a distinct checkpoint path (do not overwrite the existing `checkpoints/displacement_net.pt`).

- [ ] **Step 2: Add a benchmark/comparison cell**

Add a code cell that loads/uses the `predict_strain=True` model, calls `run_benchmark(...)`, and prints or tabulates `result["classical"]`, `result["learned"]`, and the new `result["strain"]` (`direct_rmse` vs `derived_rmse`) together.

- [ ] **Step 3: Run the notebook end-to-end**

Run: `jupyter nbconvert --to notebook --execute --inplace notebooks/03_benchmark_and_demo.ipynb`
Expected: exits without error; the new cells' outputs show both strain RMSE numbers.

- [ ] **Step 4: Commit**

```bash
git add notebooks/03_benchmark_and_demo.ipynb
git commit -m "docs: add direct-vs-derived strain comparison to benchmark notebook"
```
