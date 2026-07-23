from __future__ import annotations

from datetime import date
from io import BytesIO

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.customers.models import ACTION_STATUS_LABELS, NOTE_TYPE_LABELS, PROJECT_STATUS_LABELS, ActionItemStatus, ProjectApplicationProfile
from src.customers.export.docx_exporter import PROFILE_FIELDS
from src.customers.export.models import ExportableCustomerProject, ExportedComparisonSummary
from src.customers.export.sanitization import not_provided, sanitize_export_text


PDF_FONT_NAME = "STSong-Light"


def export_pdf(report: ExportableCustomerProject) -> bytes:
    _register_unicode_font()
    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4),
        leftMargin=0.4 * inch,
        rightMargin=0.4 * inch,
        topMargin=0.4 * inch,
        bottomMargin=0.4 * inch,
    )
    styles = _styles()
    story: list[object] = []
    story.append(Paragraph(_xml(report.report_title), styles["Title"]))
    story.append(_paragraph(f"Generated: {report.generated_at}", styles["Body"]))
    story.append(_paragraph("Source: stored local customer project data. No RAG, retrieval, OpenAI, or product comparison was run during export.", styles["Body"]))
    story.append(Spacer(1, 0.12 * inch))

    _add_key_value_section(story, styles, "Customer Overview", _customer_rows(report))
    _add_key_value_section(story, styles, "Project Overview", _project_rows(report))
    story.append(Paragraph("Deterministic Project Summary", styles["Heading2"]))
    story.append(_paragraph(report.deterministic_summary, styles["Body"]))
    _add_key_value_section(story, styles, "Application Profile", _profile_rows(report.application_profile))
    _add_notes(story, styles, "Technical Risks", report.technical_risks)
    _add_notes(story, styles, "Open Questions", report.open_questions)
    _add_notes(story, styles, "Customer Requirements", report.customer_requirements)
    _add_notes(story, styles, "Decisions", report.decisions)
    _add_notes(story, styles, "Internal Notes", report.internal_notes)
    _add_action_items(story, styles, report)
    _add_conversations(story, styles, report)
    _add_comparisons(story, styles, report)
    _add_bullets(story, styles, "Missing Information", report.missing_information)
    _add_bullets(story, styles, "Limitations", report.limitations)
    _add_sources(story, styles, report)
    document.build(story)
    return buffer.getvalue()


def _register_unicode_font() -> None:
    if PDF_FONT_NAME not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(UnicodeCIDFont(PDF_FONT_NAME))


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "Title": ParagraphStyle("ProjectTitle", parent=base["Title"], fontName=PDF_FONT_NAME, fontSize=18, leading=22),
        "Heading1": ParagraphStyle("ProjectHeading1", parent=base["Heading1"], fontName=PDF_FONT_NAME, fontSize=13, leading=16, spaceBefore=10),
        "Heading2": ParagraphStyle("ProjectHeading2", parent=base["Heading2"], fontName=PDF_FONT_NAME, fontSize=11, leading=14, spaceBefore=7),
        "Body": ParagraphStyle("ProjectBody", parent=base["BodyText"], fontName=PDF_FONT_NAME, fontSize=8.3, leading=10.6, alignment=TA_LEFT),
        "Small": ParagraphStyle("ProjectSmall", parent=base["BodyText"], fontName=PDF_FONT_NAME, fontSize=7.2, leading=9, alignment=TA_LEFT),
    }


def _paragraph(text: object, style: ParagraphStyle) -> Paragraph:
    return Paragraph(_xml(sanitize_export_text(text)).replace("\n", "<br/>"), style)


def _xml(text: object) -> str:
    return sanitize_export_text(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _add_key_value_section(story: list[object], styles: dict[str, ParagraphStyle], heading: str, rows: list[tuple[str, str]]) -> None:
    story.append(Paragraph(heading, styles["Heading1"]))
    data = [[_paragraph("Field", styles["Small"]), _paragraph("Value", styles["Small"])]]
    data.extend([[_paragraph(label, styles["Small"]), _paragraph(not_provided(value), styles["Small"])] for label, value in rows])
    table = Table(data, colWidths=[2.15 * inch, 7.6 * inch], repeatRows=1, hAlign="LEFT")
    _style_table(table)
    story.append(table)


def _customer_rows(report: ExportableCustomerProject) -> list[tuple[str, str]]:
    rows = [
        ("Customer", report.customer.name),
        ("Company", report.customer.company_name),
        ("Contact", report.customer.contact_name),
        ("Notes", report.customer.notes),
    ]
    if report.include_contact_details:
        rows.extend((("Email", report.customer.email), ("Phone", report.customer.phone)))
    return rows


def _project_rows(report: ExportableCustomerProject) -> list[tuple[str, str]]:
    return [
        ("Project", report.project.title),
        ("Status", PROJECT_STATUS_LABELS[report.project.status]),
        ("Application", report.project.application),
        ("Description", report.project.description),
        ("Created", report.project.created_at),
        ("Updated", report.project.updated_at),
    ]


def _profile_rows(profile: ProjectApplicationProfile | None) -> list[tuple[str, str]]:
    profile = profile or ProjectApplicationProfile(project_id="")
    return [(label, getattr(profile, field_name)) for label, field_name in PROFILE_FIELDS]


def _add_notes(story: list[object], styles: dict[str, ParagraphStyle], heading: str, notes: tuple[object, ...]) -> None:
    if not notes:
        return
    story.append(Paragraph(heading, styles["Heading1"]))
    for note in notes:
        story.append(_paragraph(f"{NOTE_TYPE_LABELS[note.note_type]} - Created: {note.created_at}", styles["Small"]))
        story.append(_paragraph(note.content, styles["Body"]))


def _add_action_items(story: list[object], styles: dict[str, ParagraphStyle], report: ExportableCustomerProject) -> None:
    if not report.action_items:
        return
    story.append(Paragraph("Action Items", styles["Heading1"]))
    headers = ("Description", "Status", "Due Date", "Overdue", "Created", "Updated")
    data: list[list[object]] = [[_paragraph(header, styles["Small"]) for header in headers]]
    today = date.today().isoformat()
    for item in report.action_items:
        overdue = bool(item.due_date and item.due_date < today and item.status != ActionItemStatus.DONE)
        values = (item.description, ACTION_STATUS_LABELS[item.status], item.due_date or "Not recorded", "Yes" if overdue else "No", item.created_at[:19], item.updated_at[:19])
        data.append([_paragraph(value, styles["Small"]) for value in values])
    table = Table(data, colWidths=[3.1 * inch, 1.0 * inch, 0.9 * inch, 0.7 * inch, 1.4 * inch, 1.4 * inch], repeatRows=1, hAlign="LEFT")
    _style_table(table)
    story.append(table)


def _add_conversations(story: list[object], styles: dict[str, ParagraphStyle], report: ExportableCustomerProject) -> None:
    if not report.linked_conversations:
        return
    story.append(Paragraph("Linked Conversations", styles["Heading1"]))
    for conversation in report.linked_conversations:
        story.append(Paragraph(_xml(conversation.title or "Unavailable conversation"), styles["Heading2"]))
        if conversation.unavailable_notice:
            story.append(_paragraph(conversation.unavailable_notice, styles["Body"]))
            continue
        rows = [
            ("Messages", str(conversation.message_count)),
            ("Updated", conversation.updated_at),
            ("Latest user preview", conversation.latest_user_preview),
            ("Latest assistant preview", conversation.latest_assistant_preview),
        ]
        data = [[_paragraph(label, styles["Small"]), _paragraph(value, styles["Small"])] for label, value in rows]
        table = Table(data, colWidths=[1.7 * inch, 7.9 * inch], hAlign="LEFT")
        _style_table(table)
        story.append(table)
        for message in conversation.transcript:
            story.append(_paragraph(f"{message.role.title()} - {message.created_at}: {sanitize_export_text(message.content, 900)}", styles["Small"]))


def _add_comparisons(story: list[object], styles: dict[str, ParagraphStyle], report: ExportableCustomerProject) -> None:
    if not report.linked_comparisons:
        return
    story.append(Paragraph("Linked Product Comparisons", styles["Heading1"]))
    for comparison in report.linked_comparisons:
        _add_one_comparison(story, styles, comparison)


def _add_one_comparison(story: list[object], styles: dict[str, ParagraphStyle], comparison: ExportedComparisonSummary) -> None:
    story.append(Paragraph(_xml(comparison.title), styles["Heading2"]))
    if comparison.unavailable_notice:
        story.append(_paragraph(comparison.unavailable_notice, styles["Body"]))
        return
    rows = [
        ("Products", ", ".join(comparison.products)),
        ("Selected criteria", ", ".join(comparison.selected_criteria)),
        ("Recommendation", comparison.recommendation_summary),
        ("Limitations", comparison.recommendation_limitations),
        ("Structured parsing", "Complete" if comparison.structured_complete else "Incomplete"),
    ]
    data = [[_paragraph(label, styles["Small"]), _paragraph(value, styles["Small"])] for label, value in rows]
    table = Table(data, colWidths=[1.7 * inch, 7.9 * inch], hAlign="LEFT")
    _style_table(table)
    story.append(table)
    if comparison.structured_rows:
        headers = ("Criterion", "Product", "Value", "Evidence", "Citations")
        table_data: list[list[object]] = [[_paragraph(header, styles["Small"]) for header in headers]]
        for cell in comparison.structured_rows:
            table_data.append([_paragraph(value, styles["Small"]) for value in (cell.criterion, cell.product, cell.value, cell.evidence_status, ", ".join(cell.citations))])
        comparison_table = Table(table_data, colWidths=[1.8 * inch, 1.3 * inch, 3.2 * inch, 1.1 * inch, 1.2 * inch], repeatRows=1, hAlign="LEFT")
        _style_table(comparison_table)
        story.append(comparison_table)


def _add_bullets(story: list[object], styles: dict[str, ParagraphStyle], heading: str, values: tuple[str, ...]) -> None:
    if not values:
        return
    story.append(Paragraph(heading, styles["Heading1"]))
    for value in values:
        story.append(_paragraph(f"- {value}", styles["Body"]))


def _add_sources(story: list[object], styles: dict[str, ParagraphStyle], report: ExportableCustomerProject) -> None:
    sources = tuple(dict.fromkeys(source for comparison in report.linked_comparisons for source in comparison.sources))
    if not sources:
        return
    story.append(Paragraph("Appendix: Evidence and Source Summary", styles["Heading1"]))
    for source in sources:
        story.append(_paragraph(f"{source.citation_reference or 'Source'}: {source.source_title or 'Source metadata was not retained'}; Pages: {source.pages or 'Not available'}; Section: {source.section or 'Not available'}", styles["Small"]))
        if source.excerpt:
            story.append(_paragraph(source.excerpt, styles["Small"]))


def _style_table(table: Table) -> None:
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
