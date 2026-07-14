# Safe Random Canvas Translation

Only train images receive SafeRandomCanvasTranslation. Validation, outer test,
and inference use the deterministic resize pipeline from the non-augmented
ResNet-18 experiment.

- Probability: 0.8
- Maximum x shift: 16 pixels
- Maximum y shift: 16 pixels
- Fill: [255, 255, 255]
- Translation interpolation: none
- Foreground clipping: forbidden
- Seed formula: `sha256(base_seed|repeat|outer_fold|inner_fold|task_id|epoch|subject_id|sample_access_counter) mod 2^32`

Forbidden augmentations such as rotation, scaling, flips, crops, color changes,
blur, erasing, MixUp, and CutMix are not used.
