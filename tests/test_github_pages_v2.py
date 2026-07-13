from __future__ import annotations

from argparse import Namespace
from pathlib import Path

from scripts.build_github_pages import build_pages


def test_github_pages_build_mentions_v2(tmp_path: Path) -> None:
    output_root = tmp_path / "outputs"
    (output_root / "figures" / "minimap_v2").mkdir(parents=True)
    args = Namespace(output_root=output_root, site_root=tmp_path, repository_url="https://example.test/repo")

    assert build_pages(args) == 0
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "Minimap Encoding V2" in html
    assert "Animated Viewer" in html
    assert 'href="web/viewer.html"' in html
    assert 'href="web/compare.html"' in html
    assert "Red: pressure" in html
    assert "_v1" not in html
