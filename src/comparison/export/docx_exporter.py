from __future__ import annotations

from io import BytesIO

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.shared import Inches

from src.comparison.export.models import ExportableComparison
from src.comparison.export.sanitization import sanitize_text
from src.comparison.presentation import STATUS_LABELS


def export_docx(comparison: ExportableComparison) -> bytes:
    document = Document()
    section = document.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width, section.page_height = section.page_height, section.page_width
    section.left_margin = Inches(0.45)
    section.right_margin = Inches(0.45)

    document.add_heading(sanitize_text(comparison.title), level=0)
    document.add_paragraph(f"Generated: {sanitize_text(comparison.generated_at)}")
    document.add_paragraph(f"Structured extraction: {'Complete' if comparison.structured else 'Incomplete'}")
    if comparison.parse_message:
        document.add_paragraph(f"Note: {sanitize_text(comparison.parse_message)}")

    _add_context(document, comparison)
    _add_products_and_criteria(document, comparison)
    _add_summary(document, comparison)
    _add_comparison_table(document, comparison)
    _add_recommendation(document, comparison)
    _add_evidence_details(document, comparison)
    _add_sources(document, comparison)
    _add_raw_answer(document, comparison)

    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _add_context(document: Document, comparison: ExportableComparison) -> None:
    document.add_heading("Application Context", level=1)
    values = comparison.context.__dict__
    added = False
    for label, value in values.items():
        cleaned = sanitize_text(str(value))
        if cleaned:
            document.add_paragraph(f"{label.replace('_', ' ').title()}: {cleaned}")
            added = True
    if not added:
        document.add_paragraph("Not provided.")


def _add_products_and_criteria(document: Document, comparison: ExportableComparison) -> None:
    document.add_heading("Products Compared", level=1)
    for product in comparison.products:
        document.add_paragraph(sanitize_text(product), style="List Bullet")
    document.add_heading("Selected Criteria", level=1)
    for criterion in comparison.criteria:
        document.add_paragraph(sanitize_text(criterion), style="List Bullet")


def _add_summary(document: Document, comparison: ExportableComparison) -> None:
    document.add_heading("Executive Summary", level=1)
    if comparison.recommendation and comparison.recommendation.summary:
        document.add_paragraph(sanitize_text(comparison.recommendation.summary))
    else:
        document.add_paragraph("No grounded recommendation was established.")


def _add_comparison_table(document: Document, comparison: ExportableComparison) -> None:
    document.add_heading("Comparison Table", level=1)
    if not comparison.criteria_results:
        document.add_paragraph("Structured comparison table is incomplete. See raw grounded answer appendix.")
        return
    table = document.add_table(rows=1, cols=1 + len(comparison.products))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    header = table.rows[0].cells
    header[0].text = "Criterion"
    for index, product in enumerate(comparison.products, start=1):
        header[index].text = sanitize_text(product)
    for criterion in comparison.criteria_results:
        row = table.add_row().cells
        row[0].text = sanitize_text(criterion.criterion_name)
        values = {value.product_name: value for value in criterion.product_values}
        for index, product in enumerate(comparison.products, start=1):
            value = values.get(product)
            if value:
                row[index].text = f"{sanitize_text(value.display_value, 180)}\n[{STATUS_LABELS[value.evidence_status]}]"
            else:
                row[index].text = "Not found in knowledge base\n[Not found]"
            row[index].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP


def _add_recommendation(document: Document, comparison: ExportableComparison) -> None:
    document.add_heading("Recommendation", level=1)
    recommendation = comparison.recommendation
    if recommendation is None:
        document.add_paragraph("No recommendation was established.")
        return
    if recommendation.best_fit_product:
        document.add_paragraph(f"Best-fit product: {sanitize_text(recommendation.best_fit_product)}")
    else:
        document.add_paragraph("No grounded winner was established.")
    document.add_paragraph(f"Evidence status: {STATUS_LABELS[recommendation.evidence_status]}")
    document.add_paragraph(sanitize_text(recommendation.summary))
    document.add_heading("Limitations and Missing Evidence", level=2)
    document.add_paragraph(sanitize_text(recommendation.limitations or "None stated."))
    document.add_paragraph(sanitize_text(recommendation.missing_information or "None stated."))


def _add_evidence_details(document: Document, comparison: ExportableComparison) -> None:
    document.add_heading("Evidence Details", level=1)
    if not comparison.criteria_results:
        document.add_paragraph("No structured evidence cells were available.")
        return
    for criterion in comparison.criteria_results:
        document.add_heading(sanitize_text(criterion.criterion_name), level=2)
        for value in criterion.product_values:
            document.add_paragraph(
                f"{sanitize_text(value.product_name)}: {sanitize_text(value.display_value, 240)} "
                f"[{STATUS_LABELS[value.evidence_status]}]"
            )
            if value.citation_references:
                document.add_paragraph(f"Citations: {', '.join(value.citation_references)}")
            if value.evidence_excerpt:
                document.add_paragraph(sanitize_text(value.evidence_excerpt, 700))
            if value.notes:
                document.add_paragraph(f"Notes: {sanitize_text(value.notes)}")


def _add_sources(document: Document, comparison: ExportableComparison) -> None:
    document.add_heading("Sources", level=1)
    if not comparison.source_summaries:
        document.add_paragraph("No source summaries were available.")
        return
    for source in comparison.source_summaries:
        label = source.get("evidence_id") or "Source"
        document.add_paragraph(
            f"{sanitize_text(label)}: {sanitize_text(source.get('source_name', ''))}; "
            f"Pages: {sanitize_text(source.get('pages', ''))}; "
            f"Section: {sanitize_text(source.get('section_title', ''))}"
        )
        excerpt = sanitize_text(source.get("excerpt", ""), 700)
        if excerpt:
            document.add_paragraph(excerpt)


def _add_raw_answer(document: Document, comparison: ExportableComparison) -> None:
    document.add_heading("Appendix: Raw Grounded Answer", level=1)
    document.add_paragraph(sanitize_text(comparison.raw_grounded_answer or "Not available."))
