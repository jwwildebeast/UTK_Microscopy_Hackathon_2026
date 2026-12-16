# AI-DIC: A Fast ML Alternative to Digital Image Correlation

**Problem 1.23 — Microscopy Hackathon 3 (December 2026)**
*Draft project summary — 1-2 pages per submission guidelines*

## Problem

Classical Digital Image Correlation (DIC) measures sub-pixel displacement and strain fields between a reference and a loaded microscope image by solving an iterative optimization problem independently at every measurement point. This is accurate but too slow to run *during* a mechanical test — results are only available after the fact, which rules out using DIC to control the test itself (e.g. stopping as soon as a crack forms, or flagging focus drift in real time).

We built a machine-learning alternative that trades some of classical DIC's accuracy for a large speed advantage, aiming for "quasi-online" operation: a result ready before the next image in a test sequence arrives.

## Approach / Methods

Two methods were built side by side, specifically so the learned method's accuracy and speed could be benchmarked against a working classical baseline rather than against literature numbers:

1. **Classical FFT phase-correlation baseline.** A grid of independent per-point FFT cross-correlations with sub-pixel parabolic peak refinement. This is deliberately simple (a single-pass correlation, not a coarse-to-fine or iterative Gauss-Newton refinement as production DIC software would use), so it is fast but has a known accuracy ceiling as displacement approaches the correlation subset size.
2. **A learned displacement-regression CNN.** A compact U-Net-style encoder-decoder that takes a stacked reference/current image pair and directly regresses dense `u(x,y)`, `v(x,y)` displacement fields. Its final layer is bounded (`max_disp_px · tanh(...)`), so the model cannot extrapolate to physically implausible displacement magnitudes regardless of how unfamiliar an input image looks — an early version without this bound failed badly on real images for exactly that reason.
3. **Strain derivation.** Strain fields (`εxx`, `εyy`, `εxy`) and derived quantities (principal strains, von Mises equivalent strain) are computed from the predicted displacement field by finite differences, rather than predicted directly — this keeps strain physically consistent with whatever displacement field produced it, at the cost of some sensitivity to displacement-field noise (addressed partially; see Limitations).
4. **Confidence and automatic fallback.** The CNN has no dedicated confidence output, so confidence is instead estimated from how well its prediction agrees with an independent classical measurement at a sparse grid of points, gated by the classical measurement's own confidence. Points below a threshold fall back to the classical value — directly addressing the task's request for "a confidence map or an automatic fallback to classical DIC in critical regions."
5. **A live, per-frame processing pipeline.** Given a reference image and a sequence of current images, each frame is processed in turn (forward pass, confidence/fallback, strain and derived quantities, optional physical-unit conversion, timing) and handed to a callback as soon as it is ready — the same interface a real live display would use during a running test.

## Data and Train/Validation/Test Split

Real experimental data never has exact ground truth (the true displacement field is what we are trying to measure), so training relies entirely on **synthetic data**: random crops of real reference-image texture are warped by a known, randomly generated smooth displacement field (with occasional injected shear bands and crack-like discontinuities), then independently augmented with noise, blur, brightness, and contrast changes. Because the warp is applied by the generator, the ground-truth displacement is known exactly.

- **Training set:** 4,000 synthetic samples per epoch, drawn from the two real reference images using a fixed random seed (seed 0, with each sample's crop location and displacement field derived from `seed + sample index`). The same 4,000 samples are reused every epoch (in shuffled order) across 15 epochs.
- **Validation set:** 50 synthetic samples generated with a *different* seed (12345). Because each sample's randomness is seeded independently, this guarantees different crop locations and different random displacement fields than any training sample — it is a genuine held-out split in that sense. It is **not** a held-out-specimen split: both splits draw texture from the same two reference images, so it measures generalization to unseen crops and deformations of known material, not to a genuinely new specimen.
- **Real-image test set:** three real reference/current image pairs (two provided with the challenge — a light-microscopy pair and an SEM pair — plus a third pair supplied later, a conventional airbrushed speckle pattern rather than the original pairs' natural slip-line texture) with no synthetic ground truth available. These serve as a qualitative, out-of-distribution check: displacement is cross-referenced against the classical baseline where its confidence is high enough to be trustworthy, rather than scored against an exact number.

## Results

On the synthetic validation set (same displacement range the model was trained for, up to 30 px):

| Method | End-point error (px) | Time per image (ms) |
|---|---|---|
| Classical FFT phase-correlation | 18.53 | 1.6 |
| Learned CNN | 5.13 | 23.4 |

The learned model is roughly 3.6x more accurate than the classical baseline at this displacement scale, at about 15x the latency — both are far faster than would be needed to keep pace with image acquisition during a test. (The classical number looks worse than it would at smaller displacement scales; see Limitations.) The full live pipeline, including the confidence/fallback step, runs at roughly 85-220 ms per 512x512 frame on real images — slower than the CNN forward pass alone, but still comfortably fast enough.

On the real image pairs, the CNN's displacement output is broadly consistent with independent classical measurements where those measurements are reliable (e.g. a near-rigid ~14px/-11px shift on the SEM pair, and a smooth, spatially-varying displacement gradient on the third real pair that both methods independently recover).

## Limitations

This is a working baseline, not a competition-grade production system. The most significant limitations:

- **The confidence/fallback mechanism, while functioning correctly in controlled tests, is not yet informative on real data.** Its threshold was tuned against well-conditioned synthetic noise speckle; on all three real pairs, the classical measurement's own confidence ceiling is far lower (because of periodic/self-similar material texture), so the mechanism currently flags nearly everything as low-confidence rather than usefully discriminating.
- **No incremental/accumulated tracking across long image sequences**, no region-of-interest masking, and no ingestion of force/displacement/timestamp metadata — all named in the task brief but not exercised, since the data provided did not include a multi-frame series or that metadata.
- **No dedicated crack segmentation**; cracks are represented as discontinuities during training but not explicitly detected or flagged in the output.
- **Strain is derived by raw finite differences**, which amplifies small, out-of-distribution noise (e.g. at fiducial marks) into locally noisy strain spikes.
- The model's valid displacement range (±30 px) must currently be chosen manually before training on a new material or magnification; it is not auto-calibrated.

## Conclusion

AI-DIC demonstrates that a direct-regression CNN, trained purely on synthetic data derived from real material texture, can measure displacement at roughly 3.6x the accuracy of a simple classical baseline, at a latency well within what a running mechanical test requires. The classical baseline, confidence/fallback mechanism, and live-pipeline interface are built specifically to make the learned method's behavior checkable and its failure modes visible — which is the harder, less glamorous half of making a fast ML method trustworthy enough for scientific use. The clearest next steps are closing the confidence-mechanism's real-data gap and validating against a genuine multi-frame test sequence once one is available.
