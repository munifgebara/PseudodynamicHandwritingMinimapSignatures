# Statistical Comparison

Comparisons use one aggregated prediction per subject. Holm-Bonferroni is applied across the three task comparisons.

| Comparison | N | Delta Macro F1 | 95% CI | Permutation p | McNemar p | Holm p | Supports improvement |
|---|---:|---:|---|---:|---:|---:|---|
| ensemble_vs_task_1 | 72 | 0.0012 | [-0.0529, 0.0559] | 1.0000 | 1.0000 | 1.0000 | False |
| ensemble_vs_task_3 | 75 | 0.1458 | [0.0199, 0.2706] | 0.0366 | 0.0433 | 0.0732 | False |
| ensemble_vs_task_7 | 75 | 0.2521 | [0.1178, 0.3916] | 0.0020 | 0.0013 | 0.0060 | True |

## Limitations

- Task 1 has fewer available subjects, so task 1 comparisons use the paired intersection.
- No improvement is claimed when the confidence interval contains zero or adjusted p-values do not support it.
