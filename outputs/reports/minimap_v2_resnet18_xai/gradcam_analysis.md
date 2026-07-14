# Grad-CAM Analysis

Grad-CAM used layer4[-1] and predicted-class targets for quantitative summaries.

| method | deletion_auc | insertion_auc | stability | foreground_ratio | runtime_seconds |
| --- | --- | --- | --- | --- | --- |
| gradcam | 0.583615 | 0.641076 | 0.584908 | 0.057572 | 21.720809 |
| integrated_gradients | 0.564229 | 0.631046 | 0.743882 | 0.879567 | 0.000000 |
| occlusion | 0.565234 | 0.669663 | 0.871258 | 0.119065 | 94.269837 |