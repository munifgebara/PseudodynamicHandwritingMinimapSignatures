# ResNet-18 Direct Minimap V2

GitHub issue: GH-22

This namespace evaluates pretrained ResNet-18 directly on Minimap V2 PNG pixels.
SafeRandomCanvasTranslation is applied only to training images.

## Dataset

- Subjects: 75
- Class distribution: {'H': 38, 'PD': 37}
- Images by task: {'1': 72, '3': 75, '7': 75}
- Missing tasks: 3

## Splits

- Source checksum: `ca8d48f4647da949a4fe73dabc79e68d91e44f618ba1050bac52b147a6bf5dcf`
- Existing LPQ baseline splits are reused without regeneration.

## Ensemble Result

- Macro F1: 0.5601
- Balanced accuracy: 0.5711
- ROC AUC: 0.6024
