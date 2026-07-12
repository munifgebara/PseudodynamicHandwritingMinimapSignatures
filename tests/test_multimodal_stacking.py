from pdhms.ml.dynamic_minimap_fusion_runner import _subject_level_rows


def test_multimodal_stacking_is_marked_unavailable_when_not_executed() -> None:
    rows = []

    subject_rows = _subject_level_rows(rows)

    stacking = [row for row in subject_rows if row["representation"] == "multimodal_stacking"]
    assert stacking
    assert stacking[0]["status"] == "unavailable"
    assert stacking[0]["probability_pd"] == ""
