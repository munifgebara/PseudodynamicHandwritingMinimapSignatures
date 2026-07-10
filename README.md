# Pseudodynamic Handwriting Minimap Signatures

Project page: https://munifgebara.github.io/PseudodynamicHandwritingMinimapSignatures/

Interactive viewer: https://munifgebara.github.io/PseudodynamicHandwritingMinimapSignatures/web/viewer.html

Pseudo-dynamic handwriting minimap signatures are compact visual representations of online handwriting trajectories. This repository focuses on the PaHaW dataset and supports exploratory Parkinson's disease handwriting analysis, visual analytics, and future classification experiments.

This is a research software project. It is not a medical diagnosis system and should not be described or used as a replacement for clinical assessment.

## Current Scope

The first implemented workflow generates V1 minimap PNG images from PaHaW `.svc` files.

V1 converts each handwriting trajectory into a square image where dynamic handwriting attributes are encoded visually:

- White background.
- Velocity maps to the red channel.
- Pen altitude maps to the green channel.
- Pen azimuth maps to the blue channel.
- Pressure maps to line width.
- Pen-in-air segments render as very light gray dashed lines.
- Time is used only to compute velocity.
- Pauses and acceleration are not represented in V1.

The implementation is intentionally modular: scripts stay thin, while reusable loading, preprocessing, normalization, and rendering logic lives under `src/pdhms/`.

## Dataset Layout

Raw PaHaW files are expected under:

```text
dataset/PaHaW/
```

Expected raw dataset structure:

```text
dataset/PaHaW/
|-- PaHaW_files/
|-- PaHaW_matlab/
|-- PaHaW_public/
`-- PaHaW_licence_agreement_signed.pdf
```

The raw dataset must not be modified. Generated files are written outside the raw dataset folders.

Generated minimap images are written to:

```text
dataset/minimaps/
```

Example output path:

```text
dataset/minimaps/task_02/subject_00053_task_02_v1.png
```

## PaHaW `.svc` Format

Each `.svc` file starts with a point count on the first line. Remaining lines contain seven columns:

```text
y x timestamp state azimuth altitude pressure
```

Important: PaHaW stores `y` before `x`. The loader preserves this order and exposes named columns through the `SVCData` object.

Column meaning:

| Column | Name | Meaning |
|---:|---|---|
| 1 | `y` | Y coordinate |
| 2 | `x` | X coordinate |
| 3 | `timestamp` | Timestamp in milliseconds |
| 4 | `state` | `1` = pen on surface, `0` = pen in air |
| 5 | `azimuth` | Pen azimuth |
| 6 | `altitude` | Pen altitude |
| 7 | `pressure` | Pen pressure |

## Installation

Python 3.10 or newer is required.

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Windows PowerShell, commands can also be run directly through:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Generate V1 Minimap Images

Generate a small sample:

```bash
python scripts/create_minimaps.py --dataset-root dataset/PaHaW --output-dir dataset/minimaps --limit 4 --normalization per_file
```

Generate task-specific minimaps:

```bash
python scripts/create_minimaps.py --dataset-root dataset/PaHaW --output-dir dataset/minimaps --tasks 2 --limit 4 --normalization per_file --overwrite
```

Generate minimaps for selected subjects:

```bash
python scripts/create_minimaps.py --dataset-root dataset/PaHaW --output-dir dataset/minimaps --subjects 00001 00002 --tasks 2 --normalization per_file
```

Useful options:

```text
--subjects 00001 00002
--tasks 1 2 3 4
--limit 10
--image-size 512
--normalization per_file
--normalization global
--include-air
--no-include-air
--overwrite
```

## Normalization Modes

`per_file` normalizes each `.svc` file independently. This gives stronger visual contrast and is useful for inspection.

`global` computes normalization ranges across the selected files before rendering. This is better suited for cross-subject comparison and future machine learning experiments.

## Generate Animated Viewer Data

Create multilevel JSON data for the HTML viewer:

```bash
python scripts/create_viewer_data.py --dataset-root dataset/PaHaW --output-dir dataset/viewer_data --overwrite
```

Generate a small sample:

```bash
python scripts/create_viewer_data.py --dataset-root dataset/PaHaW --output-dir dataset/viewer_data --limit-subjects 2 --overwrite
```

Useful options:

```text
--subjects 00053 00066
--tasks 1 2 3 4 5 6 7 8
--limit-subjects 2
--overwrite
```

The exporter creates:

```text
dataset/viewer_data/index.json
dataset/viewer_data/subjects/subject_00053.json
```

## Animated HTML Viewer

Browsers usually block `fetch` requests when `viewer.html` is opened directly with `file://`. Start a local static server from the repository root:

```bash
python -m http.server 8000
```

Then open:

```text
http://localhost:8000/web/viewer.html
```

The viewer loads `dataset/viewer_data/index.json`, lets you select a subject, displays available tasks on one page, and replays handwriting with 1x, 2x, 4x, and 8x playback speeds.

## GitHub Pages

The static project page is published by GitHub Actions from the repository root. During deployment, the workflow generates `dataset/viewer_data/` so the browser viewer can load subject JSON data on GitHub Pages. The workflow attempts to enable GitHub Pages automatically through `actions/configure-pages`.

1. Push changes to the default branch.
2. Open GitHub repository settings.
3. Go to Settings > Pages.
4. Select GitHub Actions as the Pages source if it is not already selected.
5. Open `https://munifgebara.github.io/PseudodynamicHandwritingMinimapSignatures/`.

If the first workflow run fails because Pages is not enabled, set Settings > Pages > Source to GitHub Actions and rerun the workflow. This repository currently uses `master` in `.github/workflows/pages.yml`. If the default branch is renamed to `main`, update the workflow branch filter from `master` to `main`.

The GitHub Pages viewer uses relative paths, so it works under the repository subpath. The viewer still depends on generated JSON files in `dataset/viewer_data/`; the Pages workflow generates those files before uploading the static artifact.

## Repository Structure

```text
.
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
|   |-- create_minimaps.py
|   `-- create_viewer_data.py
|-- src/
|   `-- pdhms/
|       |-- pahaw/
|       |-- preprocessing/
|       |-- visualization/
|       |-- features/
|       |-- ml/
|       `-- utils/
|-- tests/
`-- web/
    |-- viewer.html
    |-- css/
    `-- js/
```

Key modules:

- `pdhms.pahaw.svc_loader`: loads `.svc` files into typed data objects.
- `pdhms.pahaw.dataset_index`: indexes PaHaW files by subject, task, and repetition.
- `pdhms.preprocessing.kinematics`: computes segment velocity.
- `pdhms.preprocessing.normalization`: computes per-file and global normalization ranges.
- `pdhms.visualization.minimap_renderer`: renders V1 minimap images.
- `pdhms.visualization.viewer_exporter`: exports multilevel JSON for the animated viewer.
- `scripts/create_minimaps.py`: command-line entry point.
- `scripts/create_viewer_data.py`: viewer JSON export entry point.

## Testing

Run unit tests:

```bash
pytest
```

Or through the local virtual environment on Windows:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Minimum functional smoke test:

```bash
python scripts/create_minimaps.py --dataset-root dataset/PaHaW --output-dir dataset/minimaps --limit 4 --normalization per_file --overwrite
```

Minimum viewer data smoke test:

```bash
python scripts/create_viewer_data.py --dataset-root dataset/PaHaW --output-dir dataset/viewer_data --limit-subjects 2 --overwrite
```

## Research Roadmap

Planned project direction:

1. Generate V1 minimap images.
2. Generate visual reports comparing healthy control and Parkinson's disease handwriting groups when metadata is available.
3. Extract LBP features from minimaps.
4. Train an SVM baseline.
5. Extract handcrafted dynamic handwriting features.
6. Train classical models using dynamic features.
7. Train neural networks using minimap images.
8. Combine minimap image features with dynamic tabular features.
9. Add interactive HTML/JavaScript handwriting visualization.

Validation should be subject-level whenever possible to avoid data leakage from splitting samples belonging to the same subject across train and test sets.
