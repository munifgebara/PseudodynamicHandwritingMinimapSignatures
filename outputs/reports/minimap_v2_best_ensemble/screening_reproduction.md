# Screening Reproduction

Status: `outside_descriptive_tolerance`

The screening reproduction uses two repeats, five outer folds, fixed Logistic
Regression, tasks 1, 3, and 7, threshold 0.50, and the same fixed descriptor.
The reference metrics are descriptive targets from exploratory triage and were
not used to tune any outer-test result.

| Metric | Reference | Reproduced | Difference |
|---|---:|---:|---:|
| Macro F1 | 0.7450 | 0.7062 | -0.0388 |
| Balanced Accuracy | 0.7460 | 0.7063 | -0.0397 |
| PD Recall | 0.6760 | 0.6757 | -0.0003 |
| H Recall | 0.8160 | 0.7368 | -0.0792 |
| MCC | 0.4970 | 0.4134 | -0.0836 |
| ROC AUC | 0.7550 | 0.7681 | 0.0131 |

If the reproduction is outside tolerance, the frozen protocol remains unchanged.
