from __future__ import annotations

from pathlib import Path


def test_active_ml_modules_do_not_open_svc_files() -> None:
    forbidden = ("load_svc_file", ".svc", "dynamic_features", "age_sex")
    active_roots = [Path("src/pdhms/ml"), Path("scripts")]
    ignored_names = {
        "generate_minimaps.py",
        "validate_minimaps.py",
        "rebuild_project.py",
        "build_github_pages.py",
        "create_viewer_data.py",
    }
    offenders: list[str] = []
    for root in active_roots:
        for path in root.glob("*.py"):
            if path.name in ignored_names:
                continue
            text = path.read_text(encoding="utf-8")
            if any(item in text for item in forbidden):
                offenders.append(str(path))
    assert offenders == []


def test_project_scope_docs_do_not_define_v1_as_current() -> None:
    text = Path("README.md").read_text(encoding="utf-8").lower()
    assert "red channel | pressure" in text
    assert "velocity maps to the red channel" not in text
    assert "pressure maps to line width" not in text
