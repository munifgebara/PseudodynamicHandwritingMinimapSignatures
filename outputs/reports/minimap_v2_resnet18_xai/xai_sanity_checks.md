# XAI Sanity Checks

Parameter randomization and a reduced random-label control were used to check attribution dependence on learned parameters.

| sanity_check | gradcam_similarity | ig_similarity | status |
| --- | --- | --- | --- |
| fc randomization | 0.193646 | 0.715403 | pass |
| layer4 randomization | 0.000000 | 0.693469 | pass |
| full model randomization | 0.239100 | 0.554918 | pass |
| label-randomization control | 0.353341 | 0.000000 | reduced random-label control only |