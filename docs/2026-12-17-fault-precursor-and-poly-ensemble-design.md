# Fault precursor signal + polynomial trend ensemble — Design

## Intent and why

The LSTM fault-prediction branch (PR #13) was reviewed and works as
scaffolding, but an independent evaluation of the trained ensemble showed
it performs exactly as well as predicting "no fault" for every frame
(62.5% accuracy on both). Root cause, confirmed by reading
`sequence_synth.py`: the synthetic crack's displacement jump is a hard
step — zero for every frame before `fail_frame`, nonzero starting exactly
at `fail_frame`. A sequence that is about to fail is statistically
identical to one that never fails during the entire label-positive window
(`fail_frame - horizon` .. `fail_frame - 1`), so there is nothing in that
window for any model to learn from. This was recorded as an open ruling
in that PR rather than fixed, because it is a spec-level data-realism gap,
not an implementation bug.

This design fixes that gap, and simultaneously swaps the demo's predictor
for a much faster, closed-form one, per your request: "What about using a
pca model or maybe a polynomial regression model? The model needs to be
fast, though." We discussed three ways to turn per-frame trends into a
fault probability and picked multi-feature trend extrapolation with a
linear combiner.

## Goals

- The synthetic generator produces sequences where a failing sequence is
  genuinely distinguishable from a non-failing one during the
  label-positive window — not just after `fail_frame`.
- A new fault predictor (`FaultPolyEnsemble`) that is trained end-to-end
  with closed-form least squares only — no gradient descent, no epochs —
  and is fast enough that training an ensemble is a sub-second operation,
  not the ~90 seconds the LSTM notebook cell took.
- The demo notebook trains and plots both the LSTM ensemble and the new
  polynomial ensemble on the same held-out sequence, so the fix is visibly
  demonstrated (not just asserted) before/after.

## Non-goals

- Not deleting or modifying `fault_lstm.py`, `train_fault_lstm.py`, or
  their tests. They are reviewed, tested, working scaffolding; the new
  model is an additive sibling.
- Not producing a calibrated probability. The combiner is a plain linear
  least-squares fit against 0/1 labels (a "linear probability model"),
  clipped to [0, 1] for display — not logistic regression. Calibration is
  explicitly out of scope; the goal is speed and a real learnable signal,
  not calibrated uncertainty.
- Not adding new dependencies. Everything here is numpy (`np.polyfit`,
  `np.linalg.lstsq`) plus the existing stack.
- Not touching `sequence_features.py` — the 20 existing per-frame features
  are consumed as-is.

## Anti-goals

- This does not attempt to fix the shipped `displacement_net.pt`
  checkpoint's own ~3-6px inaccuracy (separate, pre-existing, out of
  scope, as already ruled in PR #13).
- This does not aim for a physically precise fracture-mechanics precursor
  model — only for one that is clearly detectable by the existing
  strain/confidence features, so the prediction task is genuinely
  learnable.

## Constraints

- Continue on branch `worktree-lstm-fault-prediction` (PR #13 is already
  open against `dev_jw` and this directly resolves that PR's own flagged
  ruling) — not a new branch.
- `sequence_synth.py` and `sequence_dataset.py` were both written on this
  branch, so modifying them is in scope; every other existing file stays
  untouched, matching the original plan's constraint.
- `precursor_frames=0` (the new parameter's default) must reproduce
  today's exact behavior, so the existing `test_sequence_synth.py` and
  `test_sequence_dataset.py` tests keep passing unmodified.
- TDD discipline continues: every new behavior gets a failing test first.

## Approaches considered (polynomial model)

- **A. Single-feature extrapolation** — fit one feature's (e.g. mean von
  Mises) trend and threshold it. Simplest and fastest, but brittle if the
  precursor shows up more clearly in a different feature (e.g.
  confidence).
- **B. Multi-feature extrapolation + linear combiner (chosen)** — extrapolate
  all 20 features' trends independently, then combine the 20 extrapolated
  values with one closed-form linear fit against the label. Still fully
  closed-form and fast, but robust to the precursor appearing in any
  feature or combination of features.
- **C. Polynomial-expanded single-frame classifier** — skip explicit
  time-extrapolation; expand the current frame's features with
  interaction terms and regress directly. Simplest to wire up, but isn't
  actually forecasting a trend forward, which is the framing that
  motivated this change.

Chose B: closed-form, robust to which feature carries the signal, and a
direct "forecast forward and see if it crosses a threshold" interpretation
that is easy to explain and plot.

## Decided design

### 1. Precursor signal (`sequence_synth.py`)

**Revised after builder check** — the first draft of this section defined
a `precursor_growth_px` magnitude with no grounding for whether it was
large enough to be detectable, and its claim that `precursor_frames=0`
reproduces today's exact behavior was false for the formula as drafted
(the reviewer caught both). Fixed by removing the new magnitude parameter
entirely and reusing the existing, already-designed `crack_growth_px`
rate, just started earlier — no new value to guess, and the
reproduction invariant now holds by construction.

`make_synthetic_sequence` gains one new parameter: `precursor_frames: int
= 0`. New per-frame crack displacement schedule (replaces the existing
`if fail_frame is not None and i >= fail_frame` block). Let `k = i -
fail_frame` when `fail_frame is not None`:

```python
if k >= -precursor_frames:
    jump_px = crack_growth_px * (k + precursor_frames + 1)
    u = u + jump_px * crack_step * np.cos(crack_angle)
    v = v + jump_px * crack_step * np.sin(crack_angle)
# else: unchanged, no crack contribution
```

With `precursor_frames=0`, this is `k >= 0: jump_px = crack_growth_px *
(k + 1)` — byte-for-byte today's existing formula, restricted to exactly
today's range. The reproduction invariant now holds for any value of
`crack_growth_px`, so `test_sequence_synth.py` is unaffected regardless
of other parameter values. With `precursor_frames > 0`, the same linear
growth starts `precursor_frames` frames earlier: by `fail_frame` the
displacement has already reached `crack_growth_px * precursor_frames`
(3.0px with the defaults below) — the same growth rate and the same
per-frame magnitude the original, already-reviewed design used
post-failure, just made visible earlier instead of invented from
scratch. There's a one-frame jump from 0 to `crack_growth_px` at the
window's start (`i = fail_frame - precursor_frames`), the same kind of
single-frame onset the existing post-failure code already has at
`fail_frame` — not a new kind of discontinuity.

`SyntheticFaultDataset` always calls `make_synthetic_sequence` with
`precursor_frames=self.horizon` (not a separate constructor parameter —
derived from `horizon` so the positive-label window and the
precursor-active window always coincide by construction). No new
dataset-level constructor parameter is needed.

### 2. `src/aidic/fault_poly.py` (new)

- `fit_trend_and_extrapolate(history: np.ndarray, horizon: int, degree: int = 2) -> float`
  — `history` is a 1D array of up to `lookback` most recent values of one
  feature, oldest first. Fits a `degree`-order polynomial vs. frame index
  with `np.polyfit` and evaluates it at `len(history) - 1 + horizon`. If
  `len(history) < degree + 1`, returns `history[-1]` unchanged (flat
  extrapolation) instead of fitting an underdetermined polynomial.
- `extrapolate_features(feature_history: np.ndarray, horizon: int, lookback: int = 10, degree: int = 2) -> np.ndarray`
  — `feature_history` is `(t, 20)` (all frames up to and including the
  current one). Returns a `(20,)` vector: each feature's trend over the
  last `lookback` rows (or fewer, if `t < lookback`), extrapolated to
  `horizon` frames ahead.
- `FaultPolyModel` — holds one fitted weight vector `w` of shape `(21,)`
  (20 extrapolated features + bias). `predict_proba_sequence(features: np.ndarray, horizon: int, lookback: int = 10, degree: int = 2) -> np.ndarray`
  returns a `(n_frames,)` array: for each frame `i`, extrapolate using
  `features[: i + 1]`, dot with `w`, clip to `[0, 1]`.
- `train_fault_poly_member(sequences: list[tuple[np.ndarray, np.ndarray]], horizon: int, lookback: int = 10, degree: int = 2) -> FaultPolyModel`
  — `sequences` is a list of `(features, labels)` pairs, each `features`
  `(n_frames, 20)` and `labels` `(n_frames,)`, already materialized (e.g.
  from `SyntheticFaultDataset`). For every sequence and every frame,
  extrapolate features and stack `(extrapolated_features, label)` rows
  across all sequences and frames into one design matrix; solve for `w`
  with one `np.linalg.lstsq` call.
- `FaultPolyEnsemble` — holds `list[FaultPolyModel]`.
  `predict_proba(features: np.ndarray, horizon: int, lookback: int = 10, degree: int = 2) -> tuple[np.ndarray, np.ndarray]`
  returns `(mean_proba, std_proba)`, each `(n_frames,)`, mirroring
  `FaultLSTMEnsemble.predict_proba`'s mean/std shape (numpy, not torch —
  this model family has no torch dependency at all).

### 3. `src/aidic/train_fault_poly.py` + notebook (new / updated)

`train_fault_poly_ensemble(reference_paths, displacement_model, K: int = 4, dataset_length: int = 24, seed: int = 0, horizon: int = 5, lookback: int = 10, degree: int = 2, n_frames=.., patch_size=.., step=.., subset=.., search=..) -> FaultPolyEnsemble`
mirrors `train_fault_lstm`'s role: for each of `K` members, builds a
`SyntheticFaultDataset` with a seed spaced by `k * 10_000` (same spacing
fix already applied to the LSTM notebook, for the same reason — avoid
training-data overlap between members), materializes every sequence's
`(features, labels)` via the dataset, and fits one `FaultPolyModel` with
`train_fault_poly_member`.

Notebook `06_lstm_fault_prediction_demo.ipynb` gets a new section after
the existing LSTM cells: train `train_fault_poly_ensemble` on the same
`REFS`, evaluate on the same held-out `eval_item`, and plot its
mean/std curve alongside the LSTM's on the existing lead-time plot (or a
second, directly comparable plot) — plus a wall-clock timing print
showing how much faster training was.

**"Before/after" (builder check #3):** this means LSTM-vs-polynomial on
the now-fixed dataset, not an extra cell forcing `precursor_frames=0` to
reproduce the old broken curve live. The "before" state (62.5% accuracy,
identical to the always-predict-no-fault baseline, zero sequences with
any lead time) is already documented numerically in PR #13's review and
doesn't need live reproduction in the notebook.

## What's left to the builder

- Exact test seeds, plot styling, and docstring wording.
- Whether the notebook comparison uses one shared plot or two side-by-side
  plots — whichever reads more clearly once the real numbers are in.
- Default `K`, `dataset_length`, `lookback`, `degree` values beyond what's
  pinned above may be tuned slightly for a convincing demo, as long as
  they stay fast (documented as the point of this change).
