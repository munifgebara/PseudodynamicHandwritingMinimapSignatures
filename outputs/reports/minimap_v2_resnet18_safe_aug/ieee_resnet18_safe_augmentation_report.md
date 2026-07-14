# IEEE ResNet-18 Safe Augmentation Report

## Motivation

The non-augmented ResNet-18 baseline showed low PD recall. This experiment tests
whether conservative position-only augmentation reduces dependence on absolute
stroke location.

## Minimap Encoding V2

Only Minimap Encoding V2 PNG pixels are used.

## Direct CNN Classification

The CNN receives RGB pixels only. No manual descriptor, dynamic attribute, or
demographic variable is used.

## Previous Non-Augmented Baseline

The comparator is the existing `minimap_v2_resnet18` experiment with the same
splits, architecture, optimizer, loss, class weighting, threshold, and ensemble.

## Semantic Constraints on Data Augmentation

The RGB channels are semantic. Rotation, scaling, blur, color changes, crops,
flips, erasing, MixUp, CutMix, and other augmentations are excluded.

## Safe Random Canvas Translation

The only train-time augmentation is SafeRandomCanvasTranslation on the 512 x 512
canvas before resize. The fixed probability is 0.80 and the maximum shift is
16 pixels horizontally and vertically.

## Preservation of RGB and Stroke Width

Translation uses integer pixel copying with white fill and no interpolation.
Foreground clipping is forbidden, so RGB values, pen-up lines, and stroke width
at 512 x 512 are preserved.

## Experimental Protocol

Tasks 1, 3, and 7 use task-specific ResNet-18 models. Inner folds determine
epochs and task weights. Outer test subjects do not affect training decisions.
Validation and test transforms are deterministic and receive no augmentation.

## Task-Specific Results

| Method | Macro F1 | 95% CI | Balanced Accuracy | PD Recall | H Recall | MCC | ROC AUC |
|---|---:|---|---:|---:|---:|---:|---:|
| Augmented ResNet-18 task 1 | 0.5625 | [0.4383, 0.6783] | 0.6111 | 0.2778 | 0.9444 | 0.2981 | 0.6258 |
| Augmented ResNet-18 task 3 | 0.4831 | [0.3661, 0.5942] | 0.5039 | 0.2973 | 0.7105 | 0.0086 | 0.5363 |
| Augmented ResNet-18 task 7 | 0.4796 | [0.3599, 0.5867] | 0.4804 | 0.5135 | 0.4474 | -0.0392 | 0.5014 |
| Augmented weighted ensemble | 0.5601 | [0.4444, 0.6701] | 0.5711 | 0.4054 | 0.7368 | 0.1509 | 0.6024 |

## Weighted Ensemble

The ensemble uses reliability weights computed as max(inner Macro F1 - 0.5,
0.01), normalized across available tasks.

## Comparison with No Augmentation

Paired results are stored in comparison_with_no_augmentation.json. No improvement is claimed unless the paired
CI excludes zero and the Holm-adjusted p-value supports it.

## Comparison with Handcrafted Descriptors

The augmented ensemble is also compared against LPQ RGB plus visual
geometry/stroke-width predictions using paired subject-level tests.

## Confidence Intervals

Scientific runs use 10,000 subject-level bootstrap resamplings.

## Statistical Analysis

Paired bootstrap, paired permutation tests, exact McNemar tests, and
Holm-Bonferroni correction are used.

## Discussion

Only position augmentation was evaluated. The method avoids semantic channel
changes but cannot remove the overfitting risk from a small cohort.

## Threats to Validity

Only 75 subjects are available. Tasks were selected
before this issue, and external validation remains necessary.

## Reproducibility

Split checksum: `ca8d48f4647da949a4fe73dabc79e68d91e44f618ba1050bac52b147a6bf5dcf`. Augmentation seed formula:
`sha256(base_seed|repeat|outer_fold|inner_fold|task_id|epoch|subject_id|sample_access_counter) mod 2^32`.

## Conclusions

This experiment isolates the effect of safe canvas translation under the same
direct ResNet-18 Minimap V2 evaluation protocol.

## Audit Summary

# Augmentation Audit

- Samples audited: 1046
- Translated samples: 851
- Identity samples: 195
- Clipped samples: 0
- Foreground preservation failures: 0

The audit records bounding boxes, foreground counts, shifts, source checksums,
and augmented checksums for a bounded sample of training-time transformations.
