"""Build a static GitHub Pages entry point for Minimap Encoding V2."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""

    parser = argparse.ArgumentParser(description="Build GitHub Pages content for Minimap V2.")
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--site-root", type=Path, default=Path("."))
    parser.add_argument("--repository-url", default="https://github.com/munifgebara/PseudodynamicHandwritingMinimapSignatures")
    return parser


def main() -> int:
    """CLI entry point."""

    args = build_parser().parse_args()
    return build_pages(args)


def build_pages(args: argparse.Namespace) -> int:
    """Generate a minimal V2 project page."""

    figure_root = args.output_root / "figures" / "minimap_v2"
    site_assets = args.site_root / "web" / "assets" / "minimap_v2"
    site_assets.mkdir(parents=True, exist_ok=True)
    for name in ("minimap_v2_examples.png", "encoding_legend.png", "stroke_width_scale.png"):
        source = figure_root / name
        if source.exists():
            shutil.copy2(source, site_assets / name)

    manifest_path = args.output_root / "manifests" / "minimap_v2" / "final_rebuild_manifest.json"
    manifest = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Pseudo-Dynamic Handwriting Minimaps - Encoding V2</title>
  <style>
    body {{ margin: 0; font-family: Arial, sans-serif; color: #1f2933; background: #f7f8fa; }}
    header {{ background: #111827; color: white; padding: 32px 24px; }}
    main {{ max-width: 1120px; margin: 0 auto; padding: 28px 24px 56px; }}
    section {{ margin: 28px 0; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 18px; }}
    .panel {{ background: white; border: 1px solid #d8dde6; border-radius: 8px; padding: 18px; }}
    a {{ color: #0f766e; }}
    .button-link {{ display: inline-block; margin-top: 8px; padding: 10px 14px; border-radius: 6px; background: #0f766e; color: white; font-weight: 700; text-decoration: none; }}
    img {{ max-width: 100%; height: auto; border: 1px solid #d8dde6; background: white; }}
    code {{ background: #eef2f7; padding: 2px 4px; border-radius: 4px; }}
  </style>
</head>
<body>
  <header>
    <h1>Pseudo-Dynamic Handwriting Minimaps</h1>
    <p>Minimap Encoding V2 is now the active project representation.</p>
  </header>
  <main>
    <section class="panel">
      <h2>Project Scope</h2>
      <p><strong>English:</strong> The central focus of this project is the design, generation, validation, and analysis of pseudo-dynamic handwriting minimaps. Direct handcrafted dynamic features extracted from the original signals are outside the current project scope.</p>
      <p><strong>Portuguese:</strong> O foco central deste projeto é o desenvolvimento, a geração, a validação e a análise de minimaps pseudo-dinâmicos de escrita. Features dinâmicas tabulares extraídas diretamente dos sinais originais não fazem parte do escopo atual.</p>
    </section>
    <section class="panel">
      <h2>Animated Viewer</h2>
      <p>Replay generated PaHaW viewer JSON as animated handwriting trajectories for visual inspection.</p>
      <p>
        <a class="button-link" href="web/viewer.html">Open animated viewer</a>
        <a class="button-link" href="web/compare.html">Open side-by-side viewer</a>
      </p>
      <p>GitHub Pages publishes a small sample with 5 PD and 5 H subjects. For full local use, generate <code>dataset/viewer_data</code> first and serve the repository root with <code>python -m http.server 8000</code>.</p>
    </section>
    <section class="grid">
      <div class="panel">
        <h2>Minimap Encoding V2</h2>
        <ul>
          <li>Red: pressure</li>
          <li>Green: altitude</li>
          <li>Blue: azimuth</li>
          <li>Stroke width: inverse writing speed</li>
          <li>Slow movement: thicker stroke</li>
          <li>Fast movement: thinner stroke</li>
          <li>Width range: 1-8 px</li>
        </ul>
      </div>
      <div class="panel">
        <h2>Build Manifest</h2>
        <p>Encoding version: <code>{manifest.get('encoding_version', '2.0')}</code></p>
        <p>Generated minimaps: <code>{manifest.get('minimaps_generated', 'N/A')}</code></p>
        <p>Commit: <code>{manifest.get('final_commit', 'N/A')}</code></p>
      </div>
    </section>
    <section class="grid">
      <div class="panel"><h2>Examples</h2><img src="web/assets/minimap_v2/minimap_v2_examples.png" alt="Minimap V2 examples"></div>
      <div class="panel"><h2>RGB Legend</h2><img src="web/assets/minimap_v2/encoding_legend.png" alt="Encoding legend"></div>
      <div class="panel"><h2>Stroke Width</h2><img src="web/assets/minimap_v2/stroke_width_scale.png" alt="Stroke width scale"></div>
    </section>
    <section class="panel">
      <h2>Repository</h2>
      <p><a href="{args.repository_url}">{args.repository_url}</a></p>
    </section>
  </main>
</body>
</html>
"""
    (args.site_root / "index.html").write_text(html, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
