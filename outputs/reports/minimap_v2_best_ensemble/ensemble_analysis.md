# Weighted Ensemble Analysis

The ensemble averages available task probabilities using weights estimated only
from inner grouped folds inside each outer training fold. Missing tasks are
removed and remaining weights are renormalized per subject.

| Metric | Value | 95% CI |
|---|---:|---|
| Macro F1 | 0.7321 | [0.6250, 0.8265] |
| Balanced Accuracy | 0.7326 | [0.6287, 0.8301] |
| PD Recall | 0.6757 | [0.5161, 0.8235] |
| H Recall | 0.7895 | [0.6486, 0.9143] |
| MCC | 0.4685 | [0.2613, 0.6620] |
| ROC AUC | 0.7575 | [0.6407, 0.8629] |
| PR AUC | 0.7568 | [0.6149, 0.8856] |
