# Comparison With Non-Augmented ResNet-18

| Comparison | N | Delta Macro F1 | 95% CI | Delta Bal Acc | Delta PD Recall | Delta ROC AUC | Permutation p | McNemar p | Holm p | Supports improvement |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| augmented_task_1_vs_non_augmented_task_1 | 72 | 0.0027 | [-0.0496, 0.0485] | 0.0139 | -0.0278 | 0.0093 | 1.0000 | 1.0000 | 1.0000 | False |
| augmented_task_3_vs_non_augmented_task_3 | 75 | 0.0040 | [-0.0606, 0.0732] | -0.0124 | 0.0541 | -0.0541 | 1.0000 | 1.0000 | 1.0000 | False |
| augmented_task_7_vs_non_augmented_task_7 | 75 | -0.0604 | [-0.1638, 0.0396] | -0.0679 | -0.1622 | -0.0320 | 0.3033 | 0.3018 | 1.0000 | False |
| augmented_weighted_ensemble_vs_non_augmented_weighted_ensemble | 75 | -0.0013 | [-0.1118, 0.1064] | -0.0124 | 0.0541 | -0.0007 | 1.0000 | 1.0000 | 1.0000 | False |
