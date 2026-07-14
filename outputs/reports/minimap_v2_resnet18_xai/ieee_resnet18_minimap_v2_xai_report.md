# IEEE ResNet-18 Minimap V2 XAI Report

## Motivation
The direct ResNet-18 classifier operates on RGB Minimap Encoding V2 images. This report adds model-level attribution analysis without changing the classifier.

## Research Questions
- RQ1: Which spatial regions of Minimap V2 influence ResNet-18 predictions?
- RQ2: What are the relative contributions of pressure, altitude, and azimuth channels?
- RQ3: Are the explanations faithful to the model predictions?
- RQ4: Are the explanations stable across repeated subject-grouped models?
- RQ5: How do explanations differ between correct and incorrect predictions?

## Minimap Encoding V2
Only PNG Minimap V2 images, subject IDs, task IDs, labels, predictions, checkpoints, manifests, and splits were used.

## Explained ResNet-18 Model
The selected experiment was `minimap_v2_resnet18` because it had the highest completed ResNet-18 weighted-ensemble Macro F1.
Macro F1 was 0.5614, balanced accuracy was 0.5836, and ROC AUC was 0.6031.

## OOF Explanation Protocol
Each explanation used the checkpoint for the same repeat, outer fold, and task in which the subject was in the outer test set. Leakage checks rejected any subject present in checkpoint training_subject_ids.

## Grad-CAM
Grad-CAM used `model.layer4[-1]` and the predicted class as the primary target. True-class and alternative-class maps were also saved for error analysis.

## Integrated Gradients
Integrated Gradients used a white-canvas baseline after the same ImageNet normalization as the ResNet-18 input. Channel attributions map to pressure R, altitude G, and azimuth B.

## Occlusion Sensitivity
Occlusion sensitivity used white normalized replacement windows and measured the probability drop for the predicted class.

## Spatial Attribution
Generated outer-test explanations: 1110. Leakage violations: 0.

## Semantic Channel Attribution
| group | pressure_R_mean | altitude_G_mean | azimuth_B_mean | n |
| --- | --- | --- | --- | --- |
| all | 0.351501 | 0.405995 | 0.242504 | 1110 |
| class_H | 0.357611 | 0.389224 | 0.253165 | 560 |
| class_PD | 0.345281 | 0.423071 | 0.231649 | 550 |
| task_1 | 0.354726 | 0.443795 | 0.201479 | 360 |
| task_3 | 0.348030 | 0.376199 | 0.275771 | 375 |
| task_7 | 0.351877 | 0.399502 | 0.248620 | 375 |

## Faithfulness Evaluation
| method | deletion_auc | insertion_auc | stability | foreground_ratio | runtime_seconds |
| --- | --- | --- | --- | --- | --- |
| gradcam | 0.583615 | 0.641076 | 0.584908 | 0.057572 | 21.720809 |
| integrated_gradients | 0.564229 | 0.631046 | 0.743882 | 0.879567 | 0.000000 |
| occlusion | 0.565234 | 0.669663 | 0.871258 | 0.119065 | 94.269837 |

## Stability Evaluation
Stability was estimated by comparing repeated OOF maps for the same subject, task, and method.

## Sanity Checks
| sanity_check | gradcam_similarity | ig_similarity | status |
| --- | --- | --- | --- |
| fc randomization | 0.193646 | 0.715403 | pass |
| layer4 randomization | 0.000000 | 0.693469 | pass |
| full model randomization | 0.239100 | 0.554918 | pass |
| label-randomization control | 0.353341 | 0.000000 | reduced random-label control only |

## Correct and Incorrect Predictions
Group-level maps were generated for true positives, true negatives, false positives, and false negatives. These are descriptive model-attribution summaries, not causal findings.

## Task-Level Analysis
Task-level heatmaps were generated for tasks 1, 3, and 7 using the common Minimap canvas while noting individual handwriting alignment differences.

## Discussion
The maps identify regions and semantic channels associated with model output. They do not establish clinical or neurological causality.

## Threats to Validity
The dataset is small, spatial alignment is imperfect, and ImageNet pretraining may not be optimal for minimap signatures.

## Reproducibility
The manifest records the issue, branch, commit, checkpoints, checksums, preprocessing, XAI parameters, CUDA state, outputs, and test status.

## Conclusions
XAI analysis provides a reproducible audit layer over the fixed ResNet-18 predictions, with explicit leakage checks and quantitative fidelity/stability summaries.