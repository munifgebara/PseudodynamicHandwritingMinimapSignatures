import pytest

from pdhms.utils.report_validation import assert_report_not_raw_dump, markdown_value


def test_report_validation_rejects_raw_list_dump() -> None:
    with pytest.raises(ValueError):
        assert_report_not_raw_dump("[{'macro_f1': 0.5}]")


def test_markdown_value_uses_na_for_missing_values() -> None:
    assert markdown_value(None) == "N/A"
    assert markdown_value("") == "N/A"
