# Pseudodynamic Handwriting Minimap Signatures

Project page: https://munifgebara.github.io/PseudodynamicHandwritingMinimapSignatures/

## Project Focus

**Portuguese:** O foco central deste projeto é o desenvolvimento, a geração, a validação e a análise de minimaps pseudo-dinâmicos de escrita. Features dinâmicas tabulares extraídas diretamente dos sinais originais não fazem parte do escopo atual.

**English:** The central focus of this project is the design, generation, validation, and analysis of pseudo-dynamic handwriting minimaps. Direct handcrafted dynamic features extracted from the original signals are outside the current project scope.

This is exploratory research software for computational handwriting analysis. It is not a medical diagnosis system and must not be described as a replacement for clinical assessment.

## Minimap Encoding V2

Minimap Encoding V2 is the active project representation.

| Visual element | Encoded attribute |
|---|---|
| Red channel | Pressure |
| Green channel | Altitude |
| Blue channel | Azimuth |
| Stroke width | Inverse writing speed |
| Slow movement | Thicker stroke |
| Fast movement | Thinner stroke |
| Width range | 1-8 px |
| Background | White RGB 255,255,255 |
| Pen-up segments | Light gray dashed line, width still controlled by inverse speed |

Velocity is no longer encoded in any color channel. Pressure no longer controls stroke width.

The `.svc` files are used only to load the original signals required to render minimap PNGs and generation manifests. After minimap generation, classifiers and analyses must consume only minimap images, subject IDs for grouping, task IDs for organization, and H/PD labels as targets.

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

The raw dataset must not be modified.

Generated V2 minimaps are written to:

```text
dataset/minimaps_v2/
```

Example output path:

```text
dataset/minimaps_v2/task_02/subject_00053_task_02_v2.png
```

## PaHaW `.svc` Format

Each `.svc` file starts with a point count on the first line. Remaining lines contain seven columns:

```text
y x timestamp state azimuth altitude pressure
```

Important: PaHaW stores `y` before `x`.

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

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Optional CUDA dependencies are listed in:

```bash
pip install -r requirements-gpu.txt
```

## Generate Minimap V2 Images

Generate all V2 minimaps and manifests:

```bash
python -u scripts/generate_minimaps.py --dataset-root dataset/PaHaW --output-dir dataset/minimaps_v2 --output-root outputs --device cuda --batch-size 64 --validate-cpu-gpu-equivalence --overwrite --stream-logs
```

Validate generated minimaps:

```bash
python -u scripts/validate_minimaps.py --minimaps-root dataset/minimaps_v2 --output-root outputs
```

Rebuild generated project artifacts:

```bash
python -u scripts/rebuild_project.py --dataset-root dataset/PaHaW --output-root outputs --device cuda --batch-size 64 --clean --generate --validate --build-pages --stream-logs --resume
```

## Generate Animated Viewer Data

Create JSON data for the animated HTML viewer:

```bash
python scripts/create_viewer_data.py --dataset-root dataset/PaHaW --output-dir dataset/viewer_data --overwrite
```

Generate a small local sample:

```bash
python scripts/create_viewer_data.py --dataset-root dataset/PaHaW --output-dir dataset/viewer_data --limit-subjects 2 --overwrite
```

The viewer reads:

```text
dataset/viewer_data/index.json
dataset/viewer_data/subjects/subject_00053.json
```

## Animated HTML Viewer

GitHub Pages publishes a small sample under `web/sample_viewer_data/` with 5 PD and 5 H subjects. The viewer first tries to load full local data from `dataset/viewer_data`; if that path is unavailable, it falls back to the published sample.

Browsers usually block `fetch` requests when `viewer.html` is opened directly with `file://`. Start a local static server from the repository root:

```bash
python -m http.server 8000
```

Then open:

```text
http://localhost:8000/web/viewer.html
```

The viewer lets you select a subject, displays available tasks, and replays handwriting with 1x, 2x, 4x, and 8x playback speeds.

## Canonical Scripts

| Script | Purpose |
|---|---|
| `scripts/generate_minimaps.py` | Load `.svc` files, compute task-level scaling profiles, render V2 PNGs, and save manifests. |
| `scripts/create_viewer_data.py` | Export PaHaW `.svc` files to JSON files consumed by the animated HTML viewer. |
| `scripts/validate_minimaps.py` | Validate generated V2 minimaps and create visual examples and legends. |
| `scripts/build_github_pages.py` | Rebuild the static GitHub Pages entry point for Encoding V2. |
| `scripts/rebuild_project.py` | Orchestrate cleanup, generation, validation, page rebuild, logs, checkpoints, and final manifests. |

## Outputs

```text
dataset/minimaps_v2/
dataset/viewer_data/
outputs/figures/minimap_v2/
outputs/metrics/minimap_v2/
outputs/reports/minimap_v2/
outputs/logs/minimap_v2/
outputs/manifests/minimap_v2/
```

## Documentation

- [Minimap Encoding V2](docs/MINIMAP_ENCODING_V2.md)
- [Migration to Minimap V2](docs/MIGRATION_TO_MINIMAP_V2.md)
- [Rebuilding the Project](docs/REBUILDING_THE_PROJECT.md)
- [Project Scope](docs/PROJECT_SCOPE.md)
- [Project Decisions](docs/PROJECT_DECISIONS.md)
- [Research Report Index](outputs/reports/README.md)

## Testing

```bash
pytest
ruff check .
```

If `ruff` is not installed in the current environment, install the project development dependencies or run the configured test suite with `pytest`.
