# IEEE ResNet-18 Direct Minimap V2 Report

## Motivation

This experiment evaluates whether ImageNet-pretrained ResNet-18 can classify
subjects directly from rendered Minimap Encoding V2 images.

## Project Focus

The task is exploratory Parkinson's disease handwriting analysis using visual
analytics and computational classification support, not diagnosis.

## Research Question

Can a pretrained ResNet-18 learn directly from Minimap Encoding V2 images and
match or outperform the fixed LPQ RGB plus visual geometry/stroke-width baseline
under the same subject-grouped protocol?

## Minimap Encoding V2

Only V2 PNG images are used. The model receives RGB pixels only.

## Direct Image Classification

No LPQ, LBP, HOG, GLCM, Gabor, wavelet, skeleton, geometry, explicit width, or
tabular features are computed.

## ResNet-18 Architecture

Architecture: ResNet-18. Final layer: Dropout(0.30) plus Linear(512, 2).

## ImageNet Pretraining

Weights: `ResNet18_Weights.IMAGENET1K_V1`. Checksum: `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`.

## Deterministic Image Preprocessing

Images are opened as RGB, resized directly from 512 x 512 to 224 x 224 with
bilinear interpolation, converted to float32 tensors, and normalized with the
ImageNet statistics for the selected weights.

## Absence of Data Augmentation

No random crop, flip, color jitter, rotation, erasing, MixUp, CutMix, or other
augmentation is used.

## Task-Specific Models

Separate models are trained for tasks 1, 3, and 7.

## Reliability-Weighted Ensemble

Weights are estimated only from inner training folds with
max(inner Macro F1 - 0.5, 0.01), then renormalized over available tasks.

## Subject-Grouped Evaluation

The same outer split file as the handcrafted baseline is reused. Split checksum:
`ca8d48f4647da949a4fe73dabc79e68d91e44f618ba1050bac52b147a6bf5dcf`.

## Training Protocol

Phase 1 trains only `fc`; phase 2 trains only `layer4` and `fc`. AMP is disabled.

## Individual Task Results

## Ensemble Results

| Method | Macro F1 | 95% CI | Balanced Accuracy | PD Recall | H Recall | MCC | ROC AUC |
|---|---:|---|---:|---:|---:|---:|---:|
| Handcrafted task 1 | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| ResNet-18 task 1 | 0.5598 | [0.4374, 0.6729] | 0.5972 | 0.3056 | 0.8889 | 0.2394 | 0.6165 |
| Handcrafted task 3 | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| ResNet-18 task 3 | 0.4792 | [0.3634, 0.5897] | 0.5164 | 0.2432 | 0.7895 | 0.0391 | 0.5903 |
| Handcrafted task 7 | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| ResNet-18 task 7 | 0.5400 | [0.4250, 0.6518] | 0.5484 | 0.6757 | 0.4211 | 0.1000 | 0.5334 |
| Handcrafted weighted ensemble | 0.7321 | N/A | 0.7326 | 0.6757 | 0.7895 | 0.4685 | 0.7575 |
| ResNet-18 weighted ensemble | 0.5614 | [0.4444, 0.6701] | 0.5836 | 0.3514 | 0.8158 | 0.1890 | 0.6031 |

## Comparison with Handcrafted Descriptors

Comparison results are stored in `comparison_with_handcrafted_baseline.json`.
No CNN superiority is claimed unless the confidence interval excludes zero and
the Holm-adjusted p-value supports it.

## Descriptive Comparison with the Previous PDF

The previous PDF used a different protocol, a different representation, and a
single train/test split. Metrics are not directly equivalent.

| Method | Input | Protocol | Accuracy | F1 | ROC AUC |
|---|---|---|---:|---:|---:|
| Previous PDF CNN | Local crops / different representation | Single train/test split | N/A | N/A | N/A |
| ResNet-18 Direct Minimap V2 | Full Minimap V2 PNG | 5x5 subject-grouped CV | 0.5867 | 0.5614 | 0.6031 |

## Confidence Intervals

Intervals use 10,000 subject-level bootstrap resamplings in the scientific run.

## Statistical Analysis

Paired bootstrap, paired permutation tests, exact McNemar tests, and
Holm-Bonferroni correction are used for the handcrafted comparison.

## Discussion

Transfer learning reduces but does not eliminate overfitting risk with only
75 subjects.

## Threats to Validity

Tasks were previously selected, the cohort is small, and external validation is
still required.

## Reproducibility

The run manifest records seeds, splits, transforms, CUDA metadata, versions, and
outputs.

## Conclusions

This report provides the first direct-image ResNet-18 baseline for Minimap V2
under the fixed subject-grouped protocol.
