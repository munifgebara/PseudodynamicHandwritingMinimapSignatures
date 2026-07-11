from pathlib import Path

from pdhms.ml.experiment_runner import normalize_class_label, parse_minimap_filename


def test_parse_minimap_filename_extracts_subject_and_task() -> None:
    parsed = parse_minimap_filename(Path("subject_00053_task_02_v1.png"))

    assert parsed == ("00053", 2)


def test_normalize_class_label_maps_expected_values() -> None:
    assert normalize_class_label("H") == "H"
    assert normalize_class_label("healthy control") == "H"
    assert normalize_class_label("PD") == "PD"
    assert normalize_class_label("Parkinson's disease") == "PD"
    assert normalize_class_label("ON") is None
