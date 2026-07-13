# Minimap V2 Best Ensemble

GitHub issue: GH-20 (https://github.com/munifgebara/PseudodynamicHandwritingMinimapSignatures/issues/20)

This namespace contains the fixed LPQ RGB plus visual geometry/stroke-width
Minimap Encoding V2 ensemble. Only rendered V2 PNG images, subject IDs, task
IDs, and H/PD labels are used.

## Dataset

- Subjects: 75
- H: 38
- PD: 37
- Images by task: {'1': 72, '3': 75, '7': 75}
- Missing tasks: 3 subject(s)

## Configuration

- Descriptor: `lpq_rgb_visual_geometry_width`
- Tasks: (1, 3, 7)
- Classifier: fixed Logistic Regression with C=0.1
- Threshold: 0.5
- Feature columns: 812

## Weighted Ensemble

- Macro F1: 0.7321
- Balanced accuracy: 0.7326
- PD recall: 0.6757
- H recall: 0.7895
- MCC: 0.4685
- ROC AUC: 0.7575
