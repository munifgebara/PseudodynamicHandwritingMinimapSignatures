# AGENTS.md - Pseudodynamic Handwriting Minimap Signatures

## Project Identity

This repository implements pseudo-dynamic handwriting minimap signatures for Parkinson's disease handwriting analysis using the PaHaW dataset.

The project combines:

- Python for dataset loading, preprocessing, feature extraction, minimap generation, machine learning, prediction, and reports.
- HTML, JavaScript, and CSS for interactive and animated handwriting visualizations.
- Machine learning experiments using LBP, SVM, neural networks, and later CNN/deep learning models.

The project must remain organized, reproducible, maintainable, and suitable for academic research.

English is the default language for project instructions, GitHub issues, source code identifiers, comments, docstrings, generated summaries, and user-facing project documentation unless a task explicitly requires another language.

## Mandatory GitHub Issue Rule

Every Codex task must be associated with a GitHub issue.

Codex must not implement a requested change unless the request includes a GitHub issue reference or the user explicitly asks Codex to create one first.

Accepted issue references:

- `#12`
- `GH-12`
- Full GitHub issue URL

Local issue files must not be used as the main task tracker. Do not create `docs/issues/` as a replacement for GitHub Issues unless the user explicitly requests local documentation in addition to the GitHub issue.

Before changing code, Codex must identify the GitHub issue related to the request.

Every implementation summary must mention:

- GitHub issue identifier.
- Files changed.
- How the implementation was tested.
- Next suggested step.

At the end of a completed implementation task, Codex must commit the task changes, push the branch to GitHub, and close the associated GitHub issue after a successful push. Unrelated local changes must not be included in the commit.

Commit messages, branch names, PR titles, and generated summaries should include the GitHub issue identifier whenever possible.

Suggested branch naming:

```text
issue-0001-create-minimap-generator
issue-0002-html-handwriting-viewer
issue-0003-lbp-svm-baseline
```

Suggested commit style:

```text
GH-12 create V1 minimap generator
GH-13 add handwriting viewer data exporter
GH-14 train LBP SVM baseline
```

Suggested PR title style:

```text
GH-12 - Create V1 PaHaW minimap generator
```

## Recommended GitHub Issue Template

When creating a GitHub issue, use this structure:

```markdown
## Goal
Describe the concrete objective of this issue.

## Context
Explain the research/software context and relevant project decisions.

## Requirements
- Requirement 1
- Requirement 2
- Requirement 3

## Expected outputs
- File/output 1
- File/output 2

## Acceptance criteria
- [ ] Criteria 1
- [ ] Criteria 2
- [ ] Criteria 3

## Test command
```bash
python scripts/create_minimaps.py --dataset-root dataset/PaHaW --output-dir dataset/minimaps --tasks 2 --limit 2 --normalization per_file
```
```

## Dataset Layout

The raw dataset is expected under:

```text
dataset/PaHaW/
```

Expected folders:

```text
dataset/PaHaW/PaHaW_files/
dataset/PaHaW/PaHaW_matlab/
dataset/PaHaW/PaHaW_public/
dataset/PaHaW/PaHaW_licence_agreement_signed.pdf
```

Do not modify raw files under `dataset/PaHaW/`.

Generated minimap images must be written to:

```text
dataset/minimaps/
```

Generated processed data may be written to:

```text
dataset/processed/
```

Generated viewer data may be written to:

```text
dataset/viewer_data/
```

Models, reports, metrics, and figures should be written to:

```text
outputs/models/
outputs/reports/
outputs/figures/
outputs/metrics/
```

## PaHaW `.svc` File Format

Each `.svc` file contains online handwriting data.

The first line is the number of sampled points.

From the second line onward, each row represents one sampled point with 7 columns:

```text
y x timestamp state azimuth altitude pressure
```

Column meaning:

| Column | Name | Meaning |
|---:|---|---|
| 1 | y | Y coordinate |
| 2 | x | X coordinate |
| 3 | timestamp | Timestamp in milliseconds |
| 4 | state | 1 = pen on surface, 0 = pen in air |
| 5 | azimuth | Pen azimuth |
| 6 | altitude | Pen altitude |
| 7 | pressure | Pen pressure |

Important: the file stores `y` before `x`.

In Python, use this order:

```python
SVC_COLUMNS = (
    "y",
    "x",
    "timestamp",
    "state",
    "azimuth",
    "altitude",
    "pressure",
)
```

## Visual Encoding V1

The first minimap representation must follow this encoding:

| Attribute | Visual mapping |
|---|---|
| Background | White |
| Time | Only used to compute velocity |
| Velocity | R channel / red |
| Altitude | G channel / green |
| Azimuth | B channel / blue |
| Pressure | Line width |
| Pen in air | Very light gray dashed line |
| Pauses | Not represented in V1 |
| Acceleration | Not represented in V1 |

Rendering unit:

- Draw line segments between consecutive points.
- For surface segments, draw continuous RGB lines.
- For in-air segments, draw light gray dashed lines.
- Prefer segment-level attributes computed from the average of the two endpoints.
- Compute velocity from distance over timestamp difference.

Velocity formula:

```text
velocity_i = sqrt((x2 - x1)^2 + (y2 - y1)^2) / max(timestamp2 - timestamp1, epsilon)
```

Recommended color mapping:

```text
R = normalized velocity
G = normalized altitude
B = normalized azimuth
```

Recommended RGB range for visibility on a white background:

```text
channel = 30 + 190 * normalized_value
```

Recommended pressure-to-width mapping:

```text
line_width = min_width + (max_width - min_width) * normalized_pressure
```

Suggested defaults:

```text
min_width = 0.8
max_width = 6.0
air_color = rgb(225, 225, 225)
air_width = 1.0
air_dash = [4, 4]
background = white
```

## Normalization Policy

Support both normalization modes:

1. `per_file`
   - Normalize values using only the current `.svc` file.
   - Better visual contrast.
   - Useful for presentations and visual inspection.
2. `global`
   - Normalize values using global min/max from the selected dataset scope.
   - Better for machine learning and cross-subject comparison.

Default for the first scripts:

```text
normalization = per_file
```

The code must be designed so that additional normalization strategies can be added without rewriting the renderer.

## Required Project Structure

Use this structure unless there is a strong reason to change it:

```text
PseudodynamicHandwritingMinimapSignatures/
|-- AGENTS.md
|-- README.md
|-- pyproject.toml
|-- requirements.txt
|-- dataset/
|   |-- PaHaW/
|   |-- minimaps/
|   |-- processed/
|   `-- viewer_data/
|-- docs/
|   |-- methodology/
|   `-- notes/
|-- outputs/
|   |-- figures/
|   |-- metrics/
|   |-- models/
|   `-- reports/
|-- scripts/
|   `-- create_minimaps.py
|-- src/
|   `-- pdhms/
|       |-- __init__.py
|       |-- config.py
|       |-- paths.py
|       |-- pahaw/
|       |-- preprocessing/
|       |-- visualization/
|       |-- features/
|       |-- ml/
|       `-- utils/
|-- tests/
`-- web/
    |-- css/
    `-- js/
```

## Coding Conventions

General rules:

- Use Python 3.10+.
- Use `pathlib.Path`, not raw string path concatenation.
- Use type hints.
- Use dataclasses where appropriate.
- Keep scripts thin; put reusable logic inside `src/pdhms/`.
- Avoid hardcoded absolute paths.
- Do not modify raw dataset files.
- Do not put research logic only inside notebooks.
- Prefer small, testable functions.
- Prefer explicit names over short cryptic names.
- Add docstrings to public functions and classes.
- Use English for code identifiers, filenames, comments, and docstrings.
- Use English for project documentation unless a task explicitly says otherwise.

Recommended Python dependencies:

```text
numpy
pandas
pillow
matplotlib
scikit-image
scikit-learn
joblib
tqdm
pytest
```

Optional later dependencies:

```text
torch
opencv-python
fastapi
uvicorn
```

## Script Design

Each script must have one clear intention.

### `scripts/create_minimaps.py`

Purpose:

- Load `.svc` files.
- Generate minimap PNG images.
- Save images under `dataset/minimaps/`.

Expected command:

```bash
python scripts/create_minimaps.py --dataset-root dataset/PaHaW --output-dir dataset/minimaps --tasks 2 --normalization per_file
```

Useful options:

```text
--subjects 00001 00002
--tasks 1 2 3 4
--limit 10
--image-size 512
--normalization per_file
--include-air
--overwrite
```

### Future Scripts

- `scripts/create_viewer_data.py`: convert `.svc` files into normalized JSON files for the HTML/JS viewer.
- `scripts/generate_html_viewer.py`: generate or update local HTML viewer files.
- `scripts/train_lbp_svm.py`: extract LBP features from minimap images and train an SVM baseline.
- `scripts/train_neural_network.py`: train a neural network model using minimap images or extracted features.
- `scripts/predict.py`: load a trained model and predict class for minimap images or tasks.

## Output Naming Conventions

Minimap image naming:

```text
dataset/minimaps/task_02/subject_00053_task_02_v1.png
```

Alternative with class label, when metadata is available:

```text
dataset/minimaps/task_02/PD/subject_00053_task_02_v1.png
dataset/minimaps/task_02/H/subject_00066_task_02_v1.png
```

Viewer JSON naming:

```text
dataset/viewer_data/task_02/subject_00053_task_02.json
```

Metrics naming:

```text
outputs/metrics/lbp_svm_task_02_metrics.json
outputs/reports/lbp_svm_task_02_report.md
```

Model naming:

```text
outputs/models/lbp_svm_task_02.joblib
outputs/models/neural_network_task_02.pt
```

## Testing Expectations

For each task, Codex should attempt a small test run before reporting completion.

Minimum test for minimap generation:

```bash
python scripts/create_minimaps.py --dataset-root dataset/PaHaW --output-dir dataset/minimaps --tasks 2 --limit 2 --normalization per_file
```

Minimum test for unit tests:

```bash
pytest
```

If tests cannot be run, explain why clearly.

Do not claim that tests passed unless they were actually executed.

## Research Constraints

This is an exploratory research tool, not a medical diagnosis system.

Avoid language that suggests definitive diagnosis.

Preferred terminology:

- Parkinson's disease handwriting analysis
- Visual analytics
- Computational support
- Classification experiment
- Screening support
- Pseudo-dynamic handwriting representation
- Minimap signature

Avoid:

- Automatic diagnosis
- Clinical diagnosis
- Confirmed disease detection
- Replacement for medical assessment

## Machine Learning Roadmap

The project should support experiments in this order:

1. Generate V1 minimap images.
2. Generate basic visual reports comparing H and PD subjects.
3. Extract LBP features from minimaps.
4. Train an SVM baseline.
5. Extract handcrafted dynamic handwriting features.
6. Train classical models using dynamic features.
7. Train neural networks using minimap images.
8. Combine minimap image features and dynamic tabular features.
9. Add interactive HTML/JS visualization.

Validation must be subject-level whenever possible. Avoid data leakage caused by splitting segments, crops, or points from the same subject across train and test.

## Summary Format For Codex Responses

When completing a task, Codex should answer with:

```text
GitHub issue: <issue id/title/url>

Changed files:
- ...

What was implemented:
- ...

How I tested:
- ...

Notes / limitations:
- ...

Next step:
- ...
```
