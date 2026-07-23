from __future__ import annotations

from io import BytesIO

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont

from src.comparison.export.models import ExportableComparison
from src.comparison.export.sanitization import sanitize_text
from src.comparison.presentation import STATUS_LABELS


PDF_FONT_NAME = "STSong-Light"


def export_pdf(comparison: ExportableComparison) -> bytes:
    _register_unicode_font()
    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4),
        leftMargin=0.35 * inch,
        rightMargin=0.35 * inch,
        topMargin=0.35 * inch,
        bottomMargin=0.35 * inch,
    )
    styles = _styles()
    story: list[object] = []
    story.append(Paragraph(sanitize_text(comparison.title), styles["Title"]))
    story.append(Paragraph(f"Generated: {sanitize_text(comparison.generated_at)}", styles["Body"]))
    story.append(Paragraph(f"Structured extraction: {'Complete' if comparison.structured else 'Incomplete'}", styles["Body"]))
    if comparison.parse_message:
        story.append(Paragraph(f"Note: {sanitize_text(comparison.parse_message)}", styles["Body"]))
    story.append(Spacer(1, 0.12 * inch))

    _add_paragraph_section(story, styles, "Application Context", _context_lines(comparison))
    _add_paragraph_section(story, styles, "Products Compared", comparison.products)
    _add_paragraph_section(story, styles, "Selected Criteria", comparison.criteria)
    _add_comparison_table(story, styles, comparison)
    _add_recommendation(story, styles, comparison)
    story.append(PageBreak())
    _add_evidence_details(story, styles, comparison)
    _add_sources(story, styles, comparison)
    _add_paragraph_section(story, styles, "Appendix: Raw Grounded Answer", (comparison.raw_grounded_answer or "Not available.",))
    document.build(story)
    return buffer.getvalue()


def _register_unicode_font() -> None:
    if PDF_FONT_NAME not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(UnicodeCIDFont(PDF_FONT_NAME))


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "Title": ParagraphStyle("ExportTitle", parent=base["Title"], fontName=PDF_FONT_NAME, fontSize=18, leading=22),
        "Heading1": ParagraphStyle("ExportHeading1", parent=base["Heading1"], fontName=PDF_FONT_NAME, fontSize=13, leading=16, spaceBefore=10),
        "Heading2": ParagraphStyle("ExportHeading2", parent=base["Heading2"], fontName=PDF_FONT_NAME, fontSize=11, leading=14, spaceBefore=7),
        "Body": ParagraphStyle("ExportBody", parent=base["BodyText"], fontName=PDF_FONT_NAME, fontSize=8.5, leading=11, alignment=TA_LEFT),
        "Small": ParagraphStyle("ExportSmall", parent=base["BodyText"], fontName=PDF_FONT_NAME, fontSize=7.5, leading=9.5, alignment=TA_LEFT),
    }


def _paragraph(text: str, style: ParagraphStyle) -> Paragraph:
    escaped = sanitize_text(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return Paragraph(escaped.replace("\n", "<br/>"), style)


def _add_paragraph_section(story: list[object], styles: dict[str, ParagraphStyle], heading: str, lines: tuple[str, ...]) -> None:
    story.append(Paragraph(heading, styles["Heading1"]))
    non_empty = [line for line in lines if sanitize_text(line)]
    if not non_empty:
        non_empty = ["Not provided."]
    for line in non_empty:
        story.append(_paragraph(line, styles["Body"]))


def _context_lines(comparison: ExportableComparison) -> tuple[str, ...]:
    lines = []
    for label, value in comparison.context.__dict__.items():
        cleaned = sanitize_text(str(value))
        if cleaned:
            lines.append(f"{label.replace('_', ' ').title()}: {cleaned}")
    return tuple(lines)


def _add_comparison_table(story: list[object], styles: dict[str, ParagraphStyle], comparison: ExportableComparison) -> None:
    story.append(Paragraph("Comparison Table", styles["Heading1"]))
    if not comparison.criteria_results:
        story.append(_paragraph("Structured comparison table is incomplete. See raw grounded answer appendix.", styles["Body"]))
        return
    data: list[list[object]] = [[_paragraph("Criterion", styles["Small"])] + [_paragraph(product, styles["Small"]) for product in comparison.products]]
    for criterion in comparison.criteria_results:
        row: list[object] = [_paragraph(criterion.criterion_name, styles["Small"])]
        values = {value.product_name: value for value in criterion.product_values}
        for product in comparison.products:
            value = values.get(product)
            if value:
                cell_text = f"{sanitize_text(value.display_value, 150)}\n[{STATUS_LABELS[value.evidence_status]}]"
            else:
                cell_text = "Not found in knowledge base\n[Not found]"
            row.append(_paragraph(cell_text, styles["Small"]))
        data.append(row)
    widths = [2.0 * inch] + [max(1.45 * inch, 7.2 * inch / max(len(comparison.products), 1))] * len(comparison.products)
    table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f0f2f6")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(table)


def _add_recommendation(story: list[object], styles: dict[str, ParagraphStyle], comparison: ExportableComparison) -> None:
    story.append(Paragraph("Recommendation", styles["Heading1"]))
    recommendation = comparison.recommendation
    if recommendation is None:
        story.append(_paragraph("No recommendation was established.", styles["Body"]))
        return
    if recommendation.best_fit_product:
        story.append(_paragraph(f"Best-fit product: {recommendation.best_fit_product}", styles["Body"]))
    else:
        story.append(_paragraph("No grounded winner was established.", styles["Body"]))
    story.append(_paragraph(f"Evidence status: {STATUS_LABELS[recommendation.evidence_status]}", styles["Body"]))
    story.append(_paragraph(recommendation.summary, styles["Body"]))
    story.append(Paragraph("Limitations and Missing Evidence", styles["Heading2"]))
    story.append(_paragraph(recommendation.limitations or "None stated.", styles["Body"]))
    story.append(_paragraph(recommendation.missing_information or "None stated.", styles["Body"]))


def _add_evidence_details(story: list[object], styles: dict[str, ParagraphStyle], comparison: ExportableComparison) -> None:
    story.append(Paragraph("Evidence Details", styles["Heading1"]))
    if not comparison.criteria_results:
        story.append(_paragraph("No structured evidence cells were available.", styles["Body"]))
        return
    for criterion in comparison.criteria_results:
        story.append(Paragraph(sanitize_text(criterion.criterion_name), styles["Heading2"]))
        for value in criterion.product_values:
            lines = [
                f"{value.product_name}: {sanitize_text(value.display_value, 220)} [{STATUS_LABELS[value.evidence_status]}]",
                f"Citations: {', '.join(value.citation_references)}" if value.citation_references else "",
                sanitize_text(value.evidence_excerpt, 700),
                f"Notes: {sanitize_text(value.notes)}" if value.notes else "",
            ]
            for line in lines:
                if line:
                    story.append(_paragraph(line, styles["Small"]))
            story.append(Spacer(1, 0.04 * inch))


def _add_sources(story: list[object], styles: dict[str, ParagraphStyle], comparison: ExportableComparison) -> None:
    story.append(Paragraph("Sources", styles["Heading1"]))
    if not comparison.source_summaries:
        story.append(_paragraph("No source summaries were available.", styles["Body"]))
        return
    for source in comparison.source_summaries:
        story.append(
            _paragraph(
                f"{source.get('evidence_id') or 'Source'}: {source.get('source_name', '')}; "
                f"Pages: {source.get('pages', '')}; Section: {source.get('section_title', '')}",
                styles["Small"],
            )
        )
        excerpt = sanitize_text(source.get("excerpt", ""), 700)
        if excerpt:
            story.append(_paragraph(excerpt, styles["Small"]))
