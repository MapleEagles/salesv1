from __future__ import annotations

from datetime import date
from io import BytesIO

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.shared import Inches

from src.customers.models import ACTION_STATUS_LABELS, NOTE_TYPE_LABELS, PROJECT_STATUS_LABELS, ActionItemStatus, ProjectApplicationProfile, ProjectNote
from src.customers.export.models import ExportableCustomerProject, ExportedComparisonSummary
from src.customers.export.sanitization import not_provided, sanitize_export_text


PROFILE_FIELDS = (
    ("Substrate/material A", "substrate_a"),
    ("Substrate/material B", "substrate_b"),
    ("Surface condition", "surface_condition"),
    ("Application method", "application_method"),
    ("Bond gap", "bond_gap"),
    ("Cure constraints", "cure_constraints"),
    ("Fixture-time requirement", "fixture_time_requirement"),
    ("Service-temperature range", "service_temperature"),
    ("Environmental exposure", "environmental_exposure"),
    ("Flexibility requirement", "flexibility_requirement"),
    ("Production speed", "production_speed"),
    ("Production constraints", "production_constraints"),
    ("Regulatory or safety needs", "regulatory_requirements"),
    ("Annual volume", "annual_volume"),
    ("Additional notes", "additional_context"),
)


def export_docx(report: ExportableCustomerProject) -> bytes:
    document = Document()
    section = document.sections[0]
    section.left_margin = Inches(0.7)
    section.right_margin = Inches(0.7)
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)

    document.add_heading(sanitize_export_text(report.report_title), level=0)
    document.add_paragraph(f"Generated: {sanitize_export_text(report.generated_at)}")
    document.add_paragraph("Source: stored local customer project data. No RAG, retrieval, OpenAI, or product comparison was run during export.")

    _add_customer_overview(document, report)
    _add_project_overview(document, report)
    _add_profile(document, report.application_profile)
    _add_grouped_notes(document, "Technical Risks", report.technical_risks)
    _add_grouped_notes(document, "Open Questions", report.open_questions)
    _add_grouped_notes(document, "Customer Requirements", report.customer_requirements)
    _add_grouped_notes(document, "Decisions", report.decisions)
    _add_grouped_notes(document, "Internal Notes", report.internal_notes)
    _add_action_items(document, report)
    _add_conversations(document, report)
    _add_comparisons(document, report)
    _add_missing_and_limitations(document, report)
    _add_sources_appendix(document, report)

    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _add_customer_overview(document: Document, report: ExportableCustomerProject) -> None:
    document.add_heading("Customer Overview", level=1)
    rows = [
        ("Customer", report.customer.name),
        ("Company", report.customer.company_name),
        ("Contact", report.customer.contact_name),
        ("Notes", report.customer.notes),
    ]
    if report.include_contact_details:
        rows.extend((("Email", report.customer.email), ("Phone", report.customer.phone)))
    _add_key_value_table(document, rows)


def _add_project_overview(document: Document, report: ExportableCustomerProject) -> None:
    document.add_heading("Project Overview", level=1)
    _add_key_value_table(
        document,
        [
            ("Project", report.project.title),
            ("Status", PROJECT_STATUS_LABELS[report.project.status]),
            ("Application", report.project.application),
            ("Description", report.project.description),
            ("Created", report.project.created_at),
            ("Updated", report.project.updated_at),
        ],
    )
    document.add_heading("Deterministic Project Summary", level=2)
    document.add_paragraph(sanitize_export_text(report.deterministic_summary))


def _add_profile(document: Document, profile: ProjectApplicationProfile | None) -> None:
    document.add_heading("Application Profile", level=1)
    profile = profile or ProjectApplicationProfile(project_id="")
    _add_key_value_table(document, [(label, getattr(profile, field_name)) for label, field_name in PROFILE_FIELDS])


def _add_grouped_notes(document: Document, heading: str, notes: tuple[ProjectNote, ...]) -> None:
    if not notes:
        return
    document.add_heading(heading, level=1)
    for note in notes:
        document.add_paragraph(f"{NOTE_TYPE_LABELS[note.note_type]} - Created: {sanitize_export_text(note.created_at)}")
        document.add_paragraph(sanitize_export_text(note.content))
        if note.updated_at and note.updated_at != note.created_at:
            document.add_paragraph(f"Updated: {sanitize_export_text(note.updated_at)}")


def _add_action_items(document: Document, report: ExportableCustomerProject) -> None:
    if not report.action_items:
        return
    document.add_heading("Action Items", level=1)
    table = document.add_table(rows=1, cols=6)
    table.style = "Table Grid"
    headers = ("Description", "Status", "Due Date", "Overdue", "Created", "Updated")
    for index, header in enumerate(headers):
        table.rows[0].cells[index].text = header
    for item in report.action_items:
        row = table.add_row().cells
        values = (
            item.description,
            ACTION_STATUS_LABELS[item.status],
            item.due_date or "Not recorded",
            "Yes" if _is_overdue(item) else "No",
            item.created_at,
            item.updated_at,
        )
        for index, value in enumerate(values):
            row[index].text = sanitize_export_text(value, 360)
            row[index].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP


def _add_conversations(document: Document, report: ExportableCustomerProject) -> None:
    if not report.linked_conversations:
        return
    document.add_heading("Linked Conversations", level=1)
    for conversation in report.linked_conversations:
        document.add_heading(sanitize_export_text(conversation.title or "Unavailable conversation"), level=2)
        if conversation.unavailable_notice:
            document.add_paragraph(sanitize_export_text(conversation.unavailable_notice))
            continue
        _add_key_value_table(
            document,
            [
                ("Messages", str(conversation.message_count)),
                ("Updated", conversation.updated_at),
                ("Latest user preview", conversation.latest_user_preview),
                ("Latest assistant preview", conversation.latest_assistant_preview),
            ],
        )
        if conversation.transcript:
            document.add_heading("Stored Transcript", level=3)
            for message in conversation.transcript:
                document.add_paragraph(f"{message.role.title()} - {sanitize_export_text(message.created_at)}")
                document.add_paragraph(sanitize_export_text(message.content, 1200))


def _add_comparisons(document: Document, report: ExportableCustomerProject) -> None:
    if not report.linked_comparisons:
        return
    document.add_heading("Linked Product Comparisons", level=1)
    for comparison in report.linked_comparisons:
        _add_one_comparison(document, comparison)


def _add_one_comparison(document: Document, comparison: ExportedComparisonSummary) -> None:
    document.add_heading(sanitize_export_text(comparison.title), level=2)
    if comparison.unavailable_notice:
        document.add_paragraph(sanitize_export_text(comparison.unavailable_notice))
        return
    _add_key_value_table(
        document,
        [
            ("Products", ", ".join(comparison.products)),
            ("Selected criteria", ", ".join(comparison.selected_criteria)),
            ("Generated", comparison.generated_at),
            ("Recommendation", comparison.recommendation_summary),
            ("Limitations", comparison.recommendation_limitations),
            ("Missing information", comparison.missing_information),
            ("Structured parsing", "Complete" if comparison.structured_complete else "Incomplete"),
        ],
    )
    if comparison.structured_rows:
        table = document.add_table(rows=1, cols=5)
        table.style = "Table Grid"
        headers = ("Criterion", "Product", "Value", "Evidence Status", "Citations")
        for index, header in enumerate(headers):
            table.rows[0].cells[index].text = header
        for cell in comparison.structured_rows:
            row = table.add_row().cells
            values = (cell.criterion, cell.product, cell.value, cell.evidence_status, ", ".join(cell.citations))
            for index, value in enumerate(values):
                row[index].text = sanitize_export_text(value, 300)
                row[index].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
    elif comparison.raw_answer_fallback_available:
        document.add_paragraph("Structured comparison table was not retained. Raw grounded answer fallback is available in saved data.")


def _add_missing_and_limitations(document: Document, report: ExportableCustomerProject) -> None:
    if report.missing_information:
        document.add_heading("Missing Information", level=1)
        for item in report.missing_information:
            document.add_paragraph(sanitize_export_text(item), style="List Bullet")
    if report.limitations:
        document.add_heading("Limitations", level=1)
        for item in report.limitations:
            document.add_paragraph(sanitize_export_text(item), style="List Bullet")


def _add_sources_appendix(document: Document, report: ExportableCustomerProject) -> None:
    sources = tuple(dict.fromkeys(source for comparison in report.linked_comparisons for source in comparison.sources))
    if not sources:
        return
    document.add_heading("Appendix: Evidence and Source Summary", level=1)
    for source in sources:
        document.add_paragraph(
            f"{sanitize_export_text(source.citation_reference or 'Source')}: "
            f"{sanitize_export_text(source.source_title or 'Source metadata was not retained')}; "
            f"Pages: {sanitize_export_text(source.pages or 'Not available')}; "
            f"Section: {sanitize_export_text(source.section or 'Not available')}"
        )
        if source.excerpt:
            document.add_paragraph(sanitize_export_text(source.excerpt, 700))


def _add_key_value_table(document: Document, rows: list[tuple[str, str]]) -> None:
    table = document.add_table(rows=0, cols=2)
    table.style = "Table Grid"
    for label, value in rows:
        row = table.add_row().cells
        row[0].text = sanitize_export_text(label)
        row[1].text = not_provided(value)
        row[0].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
        row[1].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP


def _is_overdue(item: object) -> bool:
    due_date = getattr(item, "due_date", "")
    status = getattr(item, "status", None)
    return bool(due_date and due_date < date.today().isoformat() and status != ActionItemStatus.DONE)
