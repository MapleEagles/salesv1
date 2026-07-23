from __future__ import annotations

from datetime import UTC, datetime
from io import BytesIO

from docx import Document

from src.customers.communications.models import GENERATION_MODE_LABELS, LANGUAGE_LABELS, STATUS_LABELS, TONE_LABELS, CommunicationDraft, CommunicationDraftExportFile
from src.customers.communications.service import draft_sources
from src.customers.export.filenames import safe_project_report_filename
from src.customers.export.sanitization import sanitize_export_text
from src.customers.models import Customer, CustomerProject


def export_draft_txt(draft: CommunicationDraft, customer: Customer, project: CustomerProject, include_evidence: bool = False) -> CommunicationDraftExportFile:
    generated_at = utc_now_iso()
    lines = [
        f"Draft title: {sanitize_export_text(draft.title)}",
        f"Customer: {sanitize_export_text(customer.name)}",
        f"Project: {sanitize_export_text(project.title)}",
        f"Status: {STATUS_LABELS[draft.status]}",
        f"Language: {LANGUAGE_LABELS[draft.language]}",
        f"Tone: {TONE_LABELS[draft.tone]}",
        "",
        f"Subject: {sanitize_export_text(draft.subject)}",
        "",
        sanitize_export_text(draft.body),
        "",
        f"Created: {sanitize_export_text(draft.created_at)}",
        f"Updated: {sanitize_export_text(draft.updated_at)}",
    ]
    if include_evidence:
        lines.extend(["", "Evidence appendix:"])
        sources = draft_sources(draft)
        if sources:
            for source in sources:
                lines.append(f"- {source.citation_marker}: {source.source_title}; pages {source.pages}; section {source.section}; {source.excerpt}")
        else:
            lines.append("- Not available in saved data.")
    content = "\n".join(lines).encode("utf-8-sig")
    return CommunicationDraftExportFile(
        filename=safe_project_report_filename(customer.name, f"{project.title}_{draft.title}", "txt", generated_at),
        mime_type="text/plain",
        content=content,
        generated_at=generated_at,
    )


def export_draft_docx(draft: CommunicationDraft, customer: Customer, project: CustomerProject, include_evidence: bool = False) -> CommunicationDraftExportFile:
    generated_at = utc_now_iso()
    document = Document()
    document.add_heading(sanitize_export_text(draft.title), level=0)
    document.add_paragraph(f"Customer: {sanitize_export_text(customer.name)}")
    document.add_paragraph(f"Project: {sanitize_export_text(project.title)}")
    document.add_paragraph(f"Status: {STATUS_LABELS[draft.status]}")
    document.add_paragraph(f"Generation mode: {GENERATION_MODE_LABELS[draft.generation_mode]}")
    document.add_paragraph(f"Language: {LANGUAGE_LABELS[draft.language]}; Tone: {TONE_LABELS[draft.tone]}")
    document.add_heading("Subject", level=1)
    document.add_paragraph(sanitize_export_text(draft.subject))
    document.add_heading("Customer-facing Body", level=1)
    document.add_paragraph(sanitize_export_text(draft.body))
    document.add_paragraph(f"Created: {sanitize_export_text(draft.created_at)}")
    document.add_paragraph(f"Updated: {sanitize_export_text(draft.updated_at)}")
    if include_evidence:
        document.add_heading("Evidence Appendix", level=1)
        sources = draft_sources(draft)
        if not sources:
            document.add_paragraph("Not available in saved data.")
        for source in sources:
            document.add_paragraph(
                f"{sanitize_export_text(source.citation_marker or 'Source')}: "
                f"{sanitize_export_text(source.source_title or 'Source metadata was not retained')}; "
                f"Pages: {sanitize_export_text(source.pages or 'Not available')}; "
                f"Section: {sanitize_export_text(source.section or 'Not available')}"
            )
            if source.excerpt:
                document.add_paragraph(sanitize_export_text(source.excerpt, 700))
    buffer = BytesIO()
    document.save(buffer)
    return CommunicationDraftExportFile(
        filename=safe_project_report_filename(customer.name, f"{project.title}_{draft.title}", "docx", generated_at),
        mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        content=buffer.getvalue(),
        generated_at=generated_at,
    )


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()
