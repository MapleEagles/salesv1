from __future__ import annotations

from src.chat.models import ChatAnswerDisplay
from src.comparison.models import ComparisonEvidenceStatus, ComparisonRequest, ComparisonResult
from src.comparison.presentation import comparison_table_rows, parse_comparison_answer, truncate_excerpt


def test_valid_structured_output_produces_table_and_statuses() -> None:
    raw = """
| Criterion | A | B |
| --- | --- | --- |
| Viscosity | 1000 cps [Supported] [E1] | Not stated [Not found] |
| Service Temperature | high [Inferred] [E2] | conflicting claims [Conflicting] [E1] [E2] |
"""
    criteria, structured, _ = parse_comparison_answer(raw, ComparisonRequest(("A", "B"), ("viscosity", "service_temperature")))

    assert structured is True
    assert criteria[0].product_values[0].value.startswith("1000")
    assert criteria[0].product_values[1].evidence_status == ComparisonEvidenceStatus.NOT_FOUND
    assert criteria[1].product_values[1].evidence_status == ComparisonEvidenceStatus.CONFLICTING


def test_missing_cells_become_not_found_and_malformed_falls_back() -> None:
    criteria, structured, message = parse_comparison_answer("plain answer", ComparisonRequest(("A", "B"), ("viscosity",)))

    assert structured is False
    assert message is not None
    assert criteria[0].product_values[0].display_value == "Not found"


def test_table_products_are_columns_and_criteria_are_rows() -> None:
    criteria, _, _ = parse_comparison_answer(
        "| Criterion | A | B |\n| --- | --- | --- |\n| Viscosity | 100 [Supported] | 200 [Supported] |",
        ComparisonRequest(("A", "B"), ("viscosity",)),
    )
    result = ComparisonResult(
        request=ComparisonRequest(("A", "B"), ("viscosity",)),
        criteria_results=criteria,
        recommendation=None,
        raw_answer="raw",
        answer_display=ChatAnswerDisplay("raw", (), (), False, "model", None, (), 0, 0, 0),
        structured=True,
    )

    rows = comparison_table_rows(result)
    assert rows[0]["Criterion"] == "Viscosity"
    assert "A" in rows[0]
    assert "[Supported]" in rows[0]["A"]


def test_long_excerpts_truncated_and_absolute_paths_hidden() -> None:
    text = r"C:\secret\file.pdf " + "A" * 400

    output = truncate_excerpt(text, 80)

    assert "C:\\secret" not in output
    assert output.endswith("[excerpt truncated]")
