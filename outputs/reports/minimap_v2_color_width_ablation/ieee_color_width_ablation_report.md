# IEEE Color and Stroke-Width Ablation Report

## Motivation

This study evaluates whether semantic RGB channels and inverse-speed stroke
width add useful information to handwriting minimaps beyond position and
pen-contact information.

## Research Questions

RQ1 asks whether semantic RGB improves classification over monochrome minimaps.
RQ2 asks whether inverse-speed stroke width improves fixed-width minimaps. RQ3
asks whether color and width provide an interaction gain. RQ4 checks whether
the findings are consistent across tasks 1, 3, and 7 and the subject-level
ensemble.

## Minimap Encoding V2

The complete V2 representation maps pressure to red, altitude to green, azimuth
to blue, and inverse log speed to stroke width. Pen-up movement remains gray and
dashed.

## Minimal Position and Pen-Contact Representation

MONO_FIXED keeps only position, trajectory, and pen contact using a monochrome
fixed-width line.

## Semantic RGB Encoding

RGB_FIXED adds the V2 semantic RGB channels while keeping the fixed stroke
width.

## Inverse-Speed Stroke Width

MONO_SPEED adds inverse-speed stroke width while keeping monochrome pen-down
strokes.

## Factorial 2x2 Experimental Design

The four variants are MONO_FIXED, RGB_FIXED, MONO_SPEED, and RGB_SPEED_V2.
Only semantic color and speed-based width are toggled.

## Image Generation and Validation

Generated images are stored under `dataset/minimaps_ablation`. RGB_SPEED_V2 is
validated against existing V2 images before scientific interpretation.

## Fixed Descriptor Pipeline

Descriptor: `lpq_rgb_visual_geometry_width`. LPQ RGB contributes 768
features and visual geometry/width contributes 44 features, for 812 features.

## Subject-Grouped Evaluation

The classifier is SimpleImputer, StandardScaler, and LogisticRegression with
C=0.1, L2 penalty, balanced class weights, liblinear solver, max_iter=5000, and
random_state=42. Threshold is 0.50. Frozen split checksum:
`ca8d48f4647da949a4fe73dabc79e68d91e44f618ba1050bac52b147a6bf5dcf`.

## Per-Task Results

Task-level rows are available in `per_variant_per_task_metrics.csv`.

## Subject-Level Ensemble Results

| Representation | Color | Speed Width | Macro F1 | 95% CI | Balanced Accuracy | PD Recall | H Recall | MCC | ROC AUC |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| MONO_FIXED | No | No | 0.5597 | [0.4399, 0.6664] | 0.5597 | 0.5405 | 0.5789 | 0.1196 | 0.5761 |
| RGB_FIXED | Yes | No | 0.5994 | [0.4822, 0.7062] | 0.5996 | 0.5676 | 0.6316 | 0.1996 | 0.6529 |
| MONO_SPEED | No | Yes | 0.6397 | [0.5249, 0.7459] | 0.6398 | 0.6216 | 0.6579 | 0.2797 | 0.7347 |
| RGB_SPEED_V2 | Yes | Yes | 0.7321 | [0.6250, 0.8265] | 0.7326 | 0.6757 | 0.7895 | 0.4685 | 0.7575 |

## Color Main Effect

Color contrasts are reported in the paired contrast table below.

## Stroke-Width Main Effect

Width contrasts are reported in the paired contrast table below.

## Color x Width Interaction

Interaction rows are available in `factorial_effects.csv`.

## Statistical Analysis

Paired subject bootstrap, paired permutation tests, exact McNemar tests, and
Holm-Bonferroni correction were applied at the subject level.

| Contrast | Delta Macro F1 | 95% CI | Delta Bal. Acc. | Delta PD Recall | Delta ROC AUC | Holm p | Supported |
|---|---:|---|---:|---:|---:|---:|---|
| Color at fixed width | 0.0397 | [-0.0676, 0.1485] | 0.0398 | 0.0270 | 0.0768 | 0.5444 | False |
| Color at speed width | 0.0924 | [0.0122, 0.1767] | 0.0928 | 0.0541 | 0.0228 | 0.1840 | False |
| Width in monochrome | 0.0801 | [-0.0372, 0.1967] | 0.0800 | 0.0811 | 0.1586 | 0.3994 | False |
| Width with color | 0.1328 | [0.0133, 0.2540] | 0.1330 | 0.1081 | 0.1046 | 0.1840 | False |
| Full V2 vs minimal | 0.1725 | [0.0589, 0.2868] | 0.1728 | 0.1351 | 0.1814 | 0.0305 | True |

## Discussion

The analysis isolates visual representation choices under a fixed descriptor,
classifier, split, and threshold. No clinical or causal claim is made.

## Threats to Validity

Tasks were preselected. Only one descriptor/classifier configuration was used.
Pen-contact information remains present in all variants. The dataset is small
and no external validation was performed.

## Reproducibility

Subjects: 75. H:
38. PD:
37. Repeats:
5. Outer folds: 5. Inner folds:
3.

## Conclusions

1. Vale a pena incluir cores semanticas? not supported by the paired ensemble contrast
2. Vale a pena incluir largura baseada na velocidade? not supported by the paired ensemble contrast
3. Vale a pena utilizar ambas simultaneamente? supported versus the minimal representation
4. Qual fator apresentou maior contribuicao? speed-based width
5. O efeito e consistente entre as tasks? see task-level rows; no claim is made from a single task alone
6. O ganho justifica a complexidade adicional da representacao? justified only if the supported contrasts and intervals are positive
