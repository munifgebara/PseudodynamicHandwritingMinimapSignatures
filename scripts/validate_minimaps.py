"""Validate Minimap Encoding V2 generated PNGs and manifests."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""

    parser = argparse.ArgumentParser(description="Validate Minimap Encoding V2 artifacts.")
    parser.add_argument("--minimaps-root", type=Path, default=Path("dataset/minimaps_v2"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--manifest", type=Path)
    return parser


def main() -> int:
    """CLI entry point."""

    args = build_parser().parse_args()
    manifest = args.manifest or args.output_root / "manifests" / "minimap_v2" / "image_manifests.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    images = payload.get("images", [])
    validation = validate_images(images)
    report_root = args.output_root / "reports" / "minimap_v2"
    figure_root = args.output_root / "figures" / "minimap_v2"
    metrics_root = args.output_root / "metrics" / "minimap_v2"
    report_root.mkdir(parents=True, exist_ok=True)
    figure_root.mkdir(parents=True, exist_ok=True)
    metrics_root.mkdir(parents=True, exist_ok=True)
    (metrics_root / "validation_summary.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    (report_root / "validation_report.md").write_text(build_validation_report(validation), encoding="utf-8")
    (report_root / "README.md").write_text(build_readme_report(validation), encoding="utf-8")
    create_legend(figure_root / "encoding_legend.png")
    create_width_scale(figure_root / "stroke_width_scale.png")
    create_examples(images, figure_root / "minimap_v2_examples.png")
    if validation["broken_files"]:
        return 1
    return 0


def validate_images(images: list[dict[str, object]]) -> dict[str, object]:
    """Validate generated image files and V2 naming conventions."""

    broken: list[str] = []
    v1_references: list[str] = []
    width_min = None
    width_max = None
    for item in images:
        output = Path(str(item["output_file"]))
        if "_v1" in output.name:
            v1_references.append(str(output))
        if not output.exists():
            broken.append(str(output))
            continue
        try:
            with Image.open(output) as image:
                image.verify()
        except Exception:
            broken.append(str(output))
        minimum = item.get("minimum_stroke_width")
        maximum = item.get("maximum_stroke_width")
        if minimum is not None:
            width_min = minimum if width_min is None else min(width_min, minimum)
        if maximum is not None:
            width_max = maximum if width_max is None else max(width_max, maximum)
    return {
        "encoding_version": "2.0",
        "image_count": len(images),
        "broken_files": broken,
        "v1_references": v1_references,
        "observed_minimum_width": width_min,
        "observed_maximum_width": width_max,
        "status": "passed" if not broken and not v1_references else "failed",
    }


def build_validation_report(validation: dict[str, object]) -> str:
    """Build a Markdown validation report."""

    return "\n".join(
        [
            "# Minimap Encoding V2 Validation",
            "",
            "This report validates generated pseudo-dynamic handwriting minimaps.",
            "",
            "- Red channel: pressure",
            "- Green channel: altitude",
            "- Blue channel: azimuth",
            "- Stroke width: inverse log speed",
            "- Width range: 1-8 px",
            "- Background: white RGB 255,255,255",
            "",
            f"Images validated: {validation['image_count']}",
            f"Observed minimum width: {validation['observed_minimum_width']}",
            f"Observed maximum width: {validation['observed_maximum_width']}",
            f"Broken files: {len(validation['broken_files'])}",
            f"V1 references: {len(validation['v1_references'])}",
            f"Status: {validation['status']}",
            "",
        ]
    )


def build_readme_report(validation: dict[str, object]) -> str:
    """Build the Minimap V2 reports README."""

    return "\n".join(
        [
            "# Minimap Encoding V2 Reports",
            "",
            "The central focus of this project is the design, generation, validation, and analysis of pseudo-dynamic handwriting minimaps. Direct handcrafted dynamic features extracted from the original signals are outside the current project scope.",
            "",
            "## Encoding",
            "",
            "- Red: pressure",
            "- Green: altitude",
            "- Blue: azimuth",
            "- Stroke width: inverse writing speed",
            "- Width range: 1-8 px",
            "- Background: white",
            "",
            "## Validation Summary",
            "",
            f"- Images validated: {validation['image_count']}",
            f"- Broken files: {len(validation['broken_files'])}",
            f"- V1 references: {len(validation['v1_references'])}",
            f"- Status: {validation['status']}",
            "",
            "## Files",
            "",
            "- `validation_report.md`",
            "- `cpu_cuda_equivalence.md`",
            "- `outputs/figures/minimap_v2/minimap_v2_examples.png`",
            "- `outputs/figures/minimap_v2/encoding_legend.png`",
            "- `outputs/figures/minimap_v2/stroke_width_scale.png`",
            "",
        ]
    )


def create_legend(path: Path) -> None:
    """Create a visual RGB encoding legend."""

    image = Image.new("RGB", (900, 260), "white")
    draw = ImageDraw.Draw(image)
    entries = [
        ((220, 80, 80), "Red = pressure"),
        ((80, 190, 80), "Green = altitude"),
        ((80, 120, 220), "Blue = azimuth"),
        ((80, 80, 80), "Stroke width = inverse writing speed"),
    ]
    for index, (color, label) in enumerate(entries):
        y = 35 + index * 52
        draw.rectangle([40, y, 130, y + 30], fill=color)
        draw.text((155, y + 5), label, fill=(20, 20, 20))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def create_width_scale(path: Path) -> None:
    """Create an inverse-speed stroke width legend."""

    image = Image.new("RGB", (900, 260), "white")
    draw = ImageDraw.Draw(image)
    draw.text((40, 25), "Inverse log speed stroke width", fill=(20, 20, 20))
    for width in range(1, 9):
        x = 80 + (width - 1) * 95
        draw.line([x, 125, x + 60, 125], fill=(30, 30, 30), width=width)
        draw.text((x, 155), f"{width}px", fill=(20, 20, 20))
    draw.text((70, 200), "fast", fill=(20, 20, 20))
    draw.text((735, 200), "slow", fill=(20, 20, 20))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def create_examples(images: list[dict[str, object]], path: Path) -> None:
    """Create a small preview grid of generated minimaps."""

    selected = images[:4]
    thumb_size = 220
    canvas = Image.new("RGB", (thumb_size * 2 + 80, thumb_size * 2 + 120), "white")
    draw = ImageDraw.Draw(canvas)
    for idx, item in enumerate(selected):
        output = Path(str(item["output_file"]))
        if not output.exists():
            continue
        with Image.open(output).convert("RGB") as source:
            thumb = source.resize((thumb_size, thumb_size), Image.Resampling.LANCZOS)
        x = 30 + (idx % 2) * (thumb_size + 40)
        y = 45 + (idx // 2) * (thumb_size + 45)
        canvas.paste(thumb, (x, y))
        draw.text((x, y - 20), f"subject {item['subject_id']} task {int(item['task_id']):02d}", fill=(20, 20, 20))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


if __name__ == "__main__":
    raise SystemExit(main())
