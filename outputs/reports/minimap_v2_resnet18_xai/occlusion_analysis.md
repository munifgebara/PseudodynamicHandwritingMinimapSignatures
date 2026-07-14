# Occlusion Sensitivity Analysis

Occlusion sensitivity used white replacement windows and measured predicted-class probability drops.

| method | deletion_auc | insertion_auc | foreground_ratio | runtime_seconds |
| --- | --- | --- | --- | --- |
| gradcam | 0.583615 | 0.641076 | 0.057572 | 21.720809 |
| integrated_gradients | 0.564229 | 0.631046 | 0.879567 | 0.000000 |
| occlusion | 0.565234 | 0.669663 | 0.119065 | 94.269837 |