# Project Decisions

This document records the decisions that currently define the research and
software boundaries of the project. Detailed implementation rules remain in
the linked specifications and experiment reports.

## 1. Treat the minimap as the modeling boundary

**Decision:** PaHaW `.svc` signals may be read to render minimap images and to
write generation manifests. Downstream classification uses minimap PNGs,
subject identifiers for grouping, task identifiers for organization, and H/PD
labels as targets. Direct dynamic tabular features, demographics, and clinical
variables are outside the active scope.

**Why:** This keeps experiments focused on what the pseudo-dynamic visual
representation preserves and prevents undeclared signal-level information from
entering a minimap-only model.

**Consequence:** Any experiment that introduces another modality must be
defined as a separate scope and evaluated for subject leakage.

References: [Project Scope](PROJECT_SCOPE.md), GH-20, GH-24.

## 2. Use Minimap Encoding V2 as the canonical representation

**Decision:** Encoding V2 maps pressure, altitude, and azimuth to the red,
green, and blue channels. Inverse log speed controls stroke width. Pen-up
segments remain light gray and dashed on a white background.

**Why:** Separating pressure from width makes each visual channel explicit,
while inverse-speed width retains a legible representation of movement timing.
Task-level robust scaling is computed without using class labels.

**Consequence:** Experiments must identify the encoding version and preserve
the machine-readable configuration used to render their images.

References: [Minimap Encoding V2](MINIMAP_ENCODING_V2.md),
[`config/minimap_encoding_v2.json`](../config/minimap_encoding_v2.json).

## 3. Keep validation and aggregation subject-level

**Decision:** Cross-validation splits are grouped by subject and reused when
models or representations are compared. Task-level predictions are aggregated
to exactly one final prediction per subject for ensemble evaluation.

**Why:** Points, images, or tasks from one writer are correlated. Allowing one
writer to appear in both training and evaluation data would create leakage and
overstate generalization.

**Consequence:** Comparisons use paired subject-level outcomes wherever
possible, and every new experiment must verify split integrity.

References: GH-20 through GH-24 and their reports in
[`outputs/reports`](../outputs/reports/README.md).

## 4. Change one controlled factor at a time

**Decision:** Representation ablations keep subjects, tasks, splits, features,
classifier, and aggregation fixed. The GH-24 factorial experiment changes only
semantic color and inverse-speed stroke width across four variants.

**Why:** A controlled protocol makes performance differences interpretable as
representation effects rather than changes to the model or evaluation data.

**Consequence:** The canonical V2 variant must be checked against existing
renders, and statistical conclusions must include uncertainty and multiple-test
correction. GH-24 supports retaining the complete V2 representation over the
minimal monochrome fixed-width representation (Delta Macro F1 0.1725, 95% CI
[0.0589, 0.2868], Holm-adjusted p = 0.0305). It does not establish an isolated
color or width effect after correction, so those component estimates remain
provisional.

Reference: [GH-24 report](../outputs/reports/minimap_v2_color_width_ablation/ieee_color_width_ablation_report.md).

## 5. Version concise evidence, not bulk run artifacts

**Decision:** Source code, configuration, tests, methodological decisions,
compact manifests, and human-readable summaries are the preferred Git history.
Bulk attribution arrays, image batches, archives, transient logs, checkpoints,
and editor state should remain outside follow-up documentation commits unless
an issue explicitly requires them.

**Why:** Reviewable evidence supports reproducibility without making routine
clones and code review depend on gigabytes of generated files.

**Consequence:** Reports should link metrics to their protocol and source issue;
large reproducible artifacts should be regenerated or distributed through an
artifact store when one is available.

## 6. Keep claims exploratory and non-diagnostic

**Decision:** Results are described as computational handwriting-analysis and
classification experiments. They are not evidence of clinical diagnosis or a
replacement for medical assessment. XAI channel attribution is exploratory and
does not establish a causal effect.

**Why:** The dataset size, experimental design, and research context do not
support clinical deployment claims.

**Consequence:** Summaries report sample size, uncertainty, validation limits,
and negative findings alongside headline metrics.
