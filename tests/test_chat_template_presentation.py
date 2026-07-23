from __future__ import annotations

from src.chat.template_presentation import expected_sections_from_metadata, parse_template_sections
from src.chat.presentation import public_source_name


def test_expected_section_headings_render_from_markdown_answer() -> None:
    answer = """
## Direct Answer
Use the primer [E1].

## Technical Details
The document says surface prep matters [E1].
"""

    sections = parse_template_sections(answer, ("Direct Answer", "Technical Details", "Sources"))

    assert sections[0].found is True
    assert "primer" in sections[0].content
    assert sections[2].found is False


def test_malformed_model_formatting_preserves_raw_answer_path() -> None:
    sections = parse_template_sections("Plain answer without headings [E1].", ("Direct Answer",))

    assert sections[0].found is False
    assert sections[0].content == ""


def test_expected_sections_from_malformed_metadata_is_safe() -> None:
    assert expected_sections_from_metadata({"output_sections": "not-a-list"}) == ()
    assert expected_sections_from_metadata({"output_sections": ["A", "B"]}) == ("A", "B")


def test_absolute_paths_are_not_exposed_in_source_names() -> None:
    assert public_source_name(r"C:\secret\documents\file.pdf") == "file.pdf"
