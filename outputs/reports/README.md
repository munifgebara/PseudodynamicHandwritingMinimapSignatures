# Research Report Index

This index provides a compact, reviewable summary of the Minimap V2 experiment
series. Values are copied from the versioned reports. These are exploratory
classification results, not clinical or diagnostic claims.

## Executive Summary

All listed experiments use 75 subjects and subject-grouped evaluation. The
handcrafted Minimap V2 ensemble reported the strongest aggregate result in the
current series (Macro F1 0.7321; balanced accuracy 0.7326). Direct ResNet-18
experiments reported lower aggregate scores, and safe translation augmentation
did not improve them. The controlled color-width ablation placed the full V2
encoding first. Full V2 outperformed the minimal representation after Holm
correction, while the isolated color and width contrasts did not.

The GH-20 reproduction also records a screening status of
`outside_descriptive_tolerance`; its metrics should therefore be read together
with the reproduction and statistical-comparison reports rather than treated as
an independently confirmed benchmark.

## Experiment Summaries

| Issue | Experiment | Headline result | Reports |
|---|---|---|---|
| GH-20 | Fixed handcrafted Minimap V2 ensemble | 75 subjects, 222 feature rows, 812 features; Macro F1 0.7321 and balanced accuracy 0.7326. CPU/CUDA equivalence passed for 30 checked rows; screening remained outside descriptive tolerance. | [Execution](minimap_v2_best_ensemble/execution_summary.md), [ensemble](minimap_v2_best_ensemble/ensemble_analysis.md), [statistics](minimap_v2_best_ensemble/statistical_comparison.md), [reproduction](minimap_v2_best_ensemble/screening_reproduction.md) |
| GH-21 | Direct ResNet-18, no augmentation | Macro F1 0.5614 and balanced accuracy 0.5836. The reported aggregate scores were below the handcrafted ensemble. | [Execution](minimap_v2_resnet18/execution_summary.md), [comparison](minimap_v2_resnet18/comparison_with_handcrafted_baseline.md), [full report](minimap_v2_resnet18/ieee_resnet18_direct_minimap_v2_report.md) |
| GH-22 | ResNet-18 with safe translation augmentation | Macro F1 0.5601 and balanced accuracy 0.5711. The augmentation run did not improve the aggregate result over GH-21. | [Execution](minimap_v2_resnet18_safe_aug/execution_summary.md), [augmentation audit](minimap_v2_resnet18_safe_aug/augmentation_audit.md), [comparison](minimap_v2_resnet18_safe_aug/comparison_with_no_augmentation.md) |
| GH-23 | ResNet-18 explainability analysis | 1,110 outer-test explanations with zero recorded leakage violations using Grad-CAM, Integrated Gradients, and occlusion. Channel attribution remains exploratory and non-causal. | [Execution](minimap_v2_resnet18_xai/execution_summary.md), [methodology](minimap_v2_resnet18_xai/xai_methodology.md), [faithfulness](minimap_v2_resnet18_xai/faithfulness_analysis.md), [stability](minimap_v2_resnet18_xai/stability_analysis.md), [sanity checks](minimap_v2_resnet18_xai/xai_sanity_checks.md) |
| GH-24 | Semantic-color and inverse-speed-width ablation | Macro F1 increased from 0.5597 for monochrome fixed-width images to 0.7321 for full RGB plus speed width. Full V2 versus minimal was supported after Holm correction (delta 0.1725; adjusted p = 0.0305); isolated color and width contrasts were not. | [Execution](minimap_v2_color_width_ablation/execution_summary.md), [variants](minimap_v2_color_width_ablation/per_variant_analysis.md), [interaction](minimap_v2_color_width_ablation/interaction_analysis.md), [renderer validation](minimap_v2_color_width_ablation/renderer_validation.md), [full report](minimap_v2_color_width_ablation/ieee_color_width_ablation_report.md) |

## GH-24 Representation Results

| Representation | Semantic RGB | Inverse-speed width | Macro F1 | Balanced accuracy |
|---|---:|---:|---:|---:|
| `MONO_FIXED` | No | No | 0.5597 | 0.5597 |
| `RGB_FIXED` | Yes | No | 0.5994 | 0.5996 |
| `MONO_SPEED` | No | Yes | 0.6397 | 0.6398 |
| `RGB_SPEED_V2` | Yes | Yes | 0.7321 | 0.7326 |

The canonical V2 renderer matched all 222 existing comparison images by
checksum, with no renderer-validation failures. The full-versus-minimal gain
was supported after Holm correction (Delta Macro F1 0.1725, 95% CI [0.0589,
0.2868], adjusted p = 0.0305). The isolated factor estimates and positive
interaction remain provisional.

## Reading Guidance

- Start with each `execution_summary.md` for scope and headline metrics.
- Use the detailed analysis reports for uncertainty, validation, and failure
  conditions.
- Consult [Project Decisions](../../docs/PROJECT_DECISIONS.md) before extending
  the experimental protocol.
- Do not infer clinical validity or causal physiological mechanisms from these
  experiments.
