from __future__ import annotations

import csv
import io

from src.comparison.export.models import ExportableComparison
from src.comparison.export.sanitization import sanitize_text
from src.comparison.presentation import STATUS_LABELS


CSV_COLUMNS = (
    "criterion_id",
    "criterion",
    "product",
    "value",
    "evidence_status",
    "notes",
    "citation_references",
    "source_title",
    "page",
    "section",
    "excerpt",
)


def export_csv(comparison: ExportableComparison) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    source_by_evidence_id = {source.get("evidence_id", ""): source for source in comparison.source_summaries}
    if comparison.criteria_results:
        for criterion in comparison.criteria_results:
            for value in criterion.product_values:
                references = tuple(value.citation_references)
                source = _first_source(references, source_by_evidence_id)
                writer.writerow(
                    {
                        "criterion_id": sanitize_text(criterion.criterion_id),
                        "criterion": sanitize_text(criterion.criterion_name),
                        "product": sanitize_text(value.product_name),
                        "value": sanitize_text(value.display_value),
                        "evidence_status": STATUS_LABELS[value.evidence_status],
                        "notes": sanitize_text(value.notes),
                        "citation_references": ", ".join(references),
                        "source_title": sanitize_text(source.get("source_name", "")),
                        "page": sanitize_text(source.get("pages", "")),
                        "section": sanitize_text(source.get("section_title", "")),
                        "excerpt": sanitize_text(value.evidence_excerpt or source.get("excerpt", ""), 700),
                    }
                )
    else:
        writer.writerow(
            {
                "criterion_id": "",
                "criterion": "Structured table incomplete",
                "product": "",
                "value": "Available only in raw grounded answer",
                "evidence_status": "Not found",
                "notes": sanitize_text(comparison.parse_message or "Structured comparison metadata was incomplete."),
                "citation_references": ", ".join(comparison.citations),
                "source_title": "",
                "page": "",
                "section": "",
                "excerpt": sanitize_text(comparison.raw_grounded_answer, 700),
            }
        )
    return output.getvalue().encode("utf-8-sig")


def _first_source(references: tuple[str, ...], source_by_evidence_id: dict[str, dict[str, str]]) -> dict[str, str]:
    for reference in references:
        source = source_by_evidence_id.get(reference.strip("[]"))
        if source:
            return source
    return {}
