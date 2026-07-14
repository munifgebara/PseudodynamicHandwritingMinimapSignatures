# Faithfulness Analysis

Deletion AUC and insertion AUC were computed with 16 x 16 region ordering.

| method | deletion_auc | insertion_auc | runtime_seconds |
| --- | --- | --- | --- |
| gradcam | 0.583615 | 0.641076 | 21.720809 |
| integrated_gradients | 0.564229 | 0.631046 | 0.000000 |
| occlusion | 0.565234 | 0.669663 | 94.269837 |