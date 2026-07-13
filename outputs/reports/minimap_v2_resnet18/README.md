# ResNet-18 Direct Minimap V2

GitHub issue: GH-21

This namespace evaluates pretrained ResNet-18 directly on Minimap V2 PNG pixels.
No manual descriptors, dynamic attributes, demographic variables, or data
augmentation are used.

## Dataset

- Subjects: 75
- Class distribution: {'PD': 37, 'H': 38}
- Images by task: {'1': 72, '3': 75, '7': 75}
- Missing tasks: 3

## Splits

- Source checksum: `ca8d48f4647da949a4fe73dabc79e68d91e44f618ba1050bac52b147a6bf5dcf`
- Existing LPQ baseline splits are reused without regeneration.

## Ensemble Result

- Macro F1: 0.5614
- Balanced accuracy: 0.5836
- ROC AUC: 0.6031
