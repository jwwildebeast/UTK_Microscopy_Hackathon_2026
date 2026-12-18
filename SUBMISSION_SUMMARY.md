# AI-DIC: A Fast ML Alternative to Digital Image Correlation

**Problem 1.23 — Microscopy Hackathon 3 (December 2026)**
*Project summary — markdown mirror of [`report/report.pdf`](report/report.pdf) ([`report/report.tex`](report/report.tex) source), 1-2 pages per submission guidelines*

## Problem

Classical Digital Image Correlation (DIC) measures sub-pixel displacement and strain fields between a reference and a loaded microscope image by solving an iterative optimization problem independently at every measurement point. This is accurate but too slow to run *during* a mechanical test — results are only available after the fact, which rules out using DIC to control the test itself (e.g. stopping as soon as a crack forms).

We built a machine-learning alternative that trades some of classical DIC's accuracy for a large speed advantage, aiming for "quasi-online" operation: a result ready before the next image in a test sequence arrives.

## Approach / Methods

Two methods were built side by side, specifically so the learned method's accuracy and speed could be benchmarked against a working classical baseline rather than against literature numbers:

1. **Classical FFT phase-correlation baseline.** A grid of independent per-point FFT cross-correlations with sub-pixel parabolic peak refinement. This is deliberately simple (a single-pass correlation, not a coarse-to-fine or iterative Gauss-Newton refinement as production DIC software would use), so it is fast but has a known accuracy ceiling as displacement approaches the correlation subset size.
2. **A learned displacement-regression CNN.** A compact U-Net-style encoder-decoder that takes a stacked reference/current image pair and directly regresses dense `u(x,y)`, `v(x,y)` displacement fields. Its final layer is bounded (`max_disp_px · tanh(...)`), so the model cannot extrapolate to physically implausible displacement magnitudes regardless of how unfamiliar an input image looks.
3. **Strain, derived or predicted directly.** By default, strain fields (`εxx`, `εyy`, `εxy`) and derived quantities (principal strains, von Mises) are computed from the predicted displacement by finite differences (optionally smoothed first to suppress pixel-level noise). The same network can instead be trained with an extra output head that predicts strain directly, against exact synthetic ground truth; the two modes are compared in Results.
4. **Sparse agreement and classical fallback.** Low CNN/classical agreement triggers fallback only when the classical estimate independently passes its reliability threshold. Otherwise the sparse point is marked unmeasured. Dense displacement and strain are CNN estimates and are not modified or validated by this check.
5. **A live, per-frame processing pipeline.** Given a reference image and a sequence of current images, each frame is processed in turn (forward pass, confidence/fallback, strain and derived quantities, optional physical-unit conversion, timing) and handed to a callback as soon as it is ready — the same interface a real live display would use during a running test.

## Data and Train/Validation/Test Split

Real experimental data never has exact ground truth (the true displacement field is what we are trying to measure), so training relies entirely on **synthetic data**: random crops of real reference-image texture are warped by a known, randomly generated smooth displacement field, then independently augmented with noise, blur, brightness, and contrast changes. Because the warp is applied by the generator, the ground-truth displacement (and the strain derived from it) is known exactly. The generator was extended in stages to also inject a uniform rigid shift plus affine strain/rotation, and cracks that render as a visible dark gap in the current image (pixels inside the gap are excluded from the training loss and from error metrics via a validity mask, since there is no material there to displace). Training and inference run unchanged on CUDA, Apple Silicon (MPS), or CPU, auto-selected at runtime.

- **Training set:** 4,000 synthetic samples per epoch, drawn from the two real reference images using a fixed random seed (seed 0, with each sample's crop location and displacement field derived from `seed + sample index`). The same 4,000 samples are reused every epoch (in shuffled order) across 15 epochs.
- **Validation set:** 50 synthetic samples generated with a *different* seed (12345), guaranteeing different crops and displacement fields than any training sample. It is **not** a held-out-specimen split: both splits draw texture from the same two reference images, so it measures generalization to unseen crops and deformations, not to a genuinely new specimen.
- **Real-image test set:** three real reference/current image pairs (a light-microscopy pair, an SEM pair, and a third pair on a conventional airbrushed speckle pattern) with no synthetic ground truth. These serve as a qualitative, out-of-distribution check: displacement is cross-referenced against the classical baseline where its confidence is trustworthy, rather than scored against an exact number.

## Results

On the synthetic validation set (same displacement range the model was trained for, up to 30 px), the learned model is roughly 4x more accurate than the classical baseline, at a few times the latency — both far faster than needed to keep pace with image acquisition:

| Method | End-point error (px) | Time per image (ms) |
|---|---|---|
| Classical FFT phase-correlation | 18.53 | 1.9 |
| Learned CNN | 4.48 | 7.5 |

A second, smaller-scale model with a direct strain-output head shows that predicting strain directly beats deriving it from that same network's own displacement by finite differences. The classical grid method's strain is included too, but at this patch size it is uninformative: its required subset/margin leaves only one measurement point per axis, so its strain estimate is a near-constant field and scores essentially the same as guessing zero strain everywhere:

| Strain source | RMSE |
|---|---|
| Direct (CNN head) | 0.076 |
| Derived (finite difference) | 0.142 |
| Classical FFT grid | 0.103 |
| Zero (sanity) | 0.103 |

The classical number looks worse than it would at smaller displacement scales (see Limitations); the full live pipeline runs at roughly 85-220 ms per 512×512 frame on real images. A second, real-image validation pair (`new_imgs/Corum_DIC_*.tif`, a conventional airbrushed speckle pattern) gives the best real-pair classical confidence seen (mean 0.20 vs. 0.03-0.08 on the original two pairs) and displacement in the same range as classical (mean v 10.8px vs. 6.3px), though still below the 0.5 fallback threshold needed to score dense agreement.

## Limitations

This is a working baseline, not a competition-grade production system. The most significant limitations:

- **Sparse agreement is limited on the real images.** At the demo threshold, unsupported points are marked unmeasured rather than filled with low-confidence classical values. The cracked light-microscopy pair has no reliable classical reference for verifying dense strain.
- **No incremental tracking across long sequences, ROI masking, or force/timestamp ingestion** — all named in the task brief but not exercised, since the data provided had no multi-frame series or that metadata. Cracks are represented as discontinuities during training but not explicitly segmented.
- **The strain table's classical row is a correct but weak comparison.** At the small patch size the strain-head model was trained and validated on, the classical grid method's own subset/margin requirements leave only one measurement point per axis, so it cannot resolve any spatial strain variation there; the model's valid displacement range (±30 px) and length scale must still be chosen manually per material/magnification rather than auto-calibrated.

## Conclusion

AI-DIC demonstrates that a direct-regression CNN, trained purely on synthetic data, measures displacement at roughly 4x the accuracy of a simple classical baseline, at a latency well within what a running mechanical test requires. The classical baseline, confidence/fallback mechanism, and live-pipeline interface make the learned method's behavior checkable and its failure modes visible — the harder, less glamorous half of making a fast ML method trustworthy for scientific use. The clearest next steps: close the confidence mechanism's real-data gap, and validate against a genuine multi-frame test sequence.
