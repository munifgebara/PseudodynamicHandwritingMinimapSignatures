from __future__ import annotations

from pathlib import Path


def test_viewer_pages_link_each_other() -> None:
    viewer_html = Path("web/viewer.html").read_text(encoding="utf-8")
    compare_html = Path("web/compare.html").read_text(encoding="utf-8")
    compare_js = Path("web/js/compare.js").read_text(encoding="utf-8")

    assert 'href="compare.html"' in viewer_html
    assert 'href="viewer.html"' in compare_html
    assert 'src="js/compare.js"' in compare_html
    assert 'id="subject-a-select"' in compare_html
    assert 'id="subject-b-select"' in compare_html
    assert 'id="task-select"' in compare_html
    assert '"Sex", subject.sex' in compare_js
    assert '"Age", subject.age' in compare_js
    assert '"Dominant hand", subject.dominant_hand' in compare_js
