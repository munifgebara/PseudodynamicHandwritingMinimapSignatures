# IEEE Minimap V2 Best Ensemble Report

## Motivation

This report evaluates a fixed pseudo-dynamic handwriting minimap descriptor and
subject-level ensemble for exploratory Parkinson's disease handwriting analysis.

## Project Focus

The focus is Minimap Encoding V2 only. The task is computational classification
support and visual analytics, not clinical diagnosis.

## Minimap Encoding V2

Only rendered Minimap V2 PNG files were used. The red channel represents
pressure, green represents altitude, blue represents azimuth, and stroke width
is estimated visually from the raster image.

## Fixed Descriptor Configuration

Descriptor: `lpq_rgb_visual_geometry_width`. Feature columns: 812.
Tasks 1, 3, and 7 were previously selected in exploratory analysis and were not
selected again using outer test folds.

## RGB Local Phase Quantization

LPQ is computed separately on R, G, and B after fixed foreground crop, 5% margin,
white padding, and 64 x 64 bilinear resize. Window size is 5 and each channel
contributes 256 Hellinger-transformed histogram features.

## Visual Geometry and Stroke-Width Features

Geometry and visual stroke-width features are computed from the original PNG
without resizing. Pen-up gray is identified from high-intensity low-channel-
difference pixels. No original signal feature is used.

## Selected Handwriting Tasks

Tasks: 1, 3, and 7. Task 1 can have fewer subjects; missing tasks are handled by
renormalizing ensemble weights over available task predictions.

## Task-Specific Models

Each task uses SimpleImputer, StandardScaler, and fixed Logistic Regression with
C=0.1, L2 penalty, balanced class weights, liblinear solver, max_iter=5000, and
random_state=42.

## Reliability-Weighted Ensemble

Weights are estimated inside each outer training fold using inner grouped folds.
The formula is max(inner Macro F1 - 0.5, 0.01), normalized over tasks.

## Subject-Grouped Validation

Outer validation uses 5 repeated StratifiedGroupKFold splits by subject for five
repetitions. No subject is present in train and test at the same time.

## Screening Reproduction

Status: `outside_descriptive_tolerance`. Reference metrics were not used to tune
the outer test behavior.

## Individual Task Results

| Method | Macro F1 | 95% CI | Balanced Accuracy | PD Recall | H Recall | MCC | ROC AUC |
|---|---:|---|---:|---:|---:|---:|---:|
| Task 1 | 0.7336 | [0.6214, 0.8322] | 0.7361 | 0.6389 | 0.8333 | 0.4814 | 0.7855 |
| Task 3 | 0.5864 | [0.4706, 0.6925] | 0.5864 | 0.5676 | 0.6053 | 0.1730 | 0.5782 |
| Task 7 | 0.4800 | [0.3661, 0.5867] | 0.4801 | 0.4865 | 0.4737 | -0.0398 | 0.4780 |
| Weighted ensemble | 0.7321 | [0.6250, 0.8265] | 0.7326 | 0.6757 | 0.7895 | 0.4685 | 0.7575 |

## Subject-Level Ensemble Results

The weighted ensemble uses one aggregated prediction per subject for inference.

## Confidence Intervals

Confidence intervals use percentile bootstrap resampling by subject.

## Statistical Analysis

3 paired task comparisons were run with
paired permutation tests, exact McNemar tests, paired subject bootstrap CIs, and
Holm-Bonferroni correction.

## Discussion

The evaluation is an exploratory within-corpus analysis. It does not constitute
external validation.

## Threats to Validity

Tasks were preselected in an exploratory analysis of the same corpus. The sample
size is limited. External validation remains necessary.

## Reproducibility

CUDA available: True. CUDA version:
12.8. The run manifest records checksums,
splits, configuration, and output paths.

## Conclusions

The fixed descriptor and reliability-weighted ensemble provide an honest
subject-level estimate for Minimap V2 tasks 1, 3, and 7 without direct access to
original handwriting signals or demographic covariates.
