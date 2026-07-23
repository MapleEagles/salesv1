from __future__ import annotations

from src.comparison.export.filenames import collapse_separators, safe_export_filename


def test_invalid_windows_filename_characters_are_sanitized() -> None:
    filename = safe_export_filename(("A:B/100", "胶水*B?"), "docx", "2026-07-22T12:34:56+00:00")

    assert filename.endswith(".docx")
    assert "A_B_100" in filename
    assert "胶水_B" in filename
    assert not any(character in filename for character in '<>:"/\\|?*')


def test_duplicate_separators_are_collapsed() -> None:
    assert collapse_separators("product--comparison___A") == "product_comparison_A"


def test_long_names_are_truncated_and_keep_extension_and_timestamp() -> None:
    filename = safe_export_filename(("A" * 200, "B" * 200), ".pdf", "2026-07-22T12:34:56+00:00", max_length=80)

    assert len(filename) <= 80
    assert filename.endswith("_20260722-123456.pdf")


def test_filename_preserves_safe_unicode() -> None:
    filename = safe_export_filename(("胶水A", "胶水B"), "csv", "2026-07-22T12:34:56+00:00")

    assert "胶水A_vs_胶水B" in filename
    assert filename.endswith(".csv")
