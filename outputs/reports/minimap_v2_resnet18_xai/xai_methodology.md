# XAI Methodology

This analysis explains the already trained direct ResNet-18 Minimap V2 classifier.
No scientific classification model was retrained, and no augmentation was applied during explanations.
Explanations are generated only for outer-test images using checkpoints that did not train on the explained subject.

## Explained Experiment
- Source experiment: minimap_v2_resnet18
- Augmentation: none
- Macro F1: 0.5614035088
- Balanced accuracy: 0.5835704125
- ROC AUC: 0.6031294452