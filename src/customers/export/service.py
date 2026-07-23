from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime

from src.chat.models import ChatSourceSummary, ChatWorkspaceMessage
from src.chat.service import ChatService, ChatServiceError
from src.comparison.presentation import STATUS_LABELS
from src.customers.models import ProjectNoteType, ProjectSummary
from src.customers.presentation import deterministic_summary_markdown
from src.customers.service import CustomerProjectService
from src.customers.export.csv_exporter import export_action_items_csv
from src.customers.export.docx_exporter import export_docx
from src.customers.export.filenames import safe_project_report_filename
from src.customers.export.models import (
    CustomerProjectExportFile,
    CustomerProjectExportFormat,
    CustomerProjectExportOptions,
    ExportableCustomerProject,
    ExportedComparisonCell,
    ExportedComparisonSummary,
    ExportedConversationMessage,
    ExportedConversationSummary,
    ExportedSourceSummary,
)
from src.customers.export.pdf_exporter import export_pdf
from src.customers.export.sanitization import sanitize_export_text


class CustomerProjectExportError(RuntimeError):
    pass


class CustomerProjectExportService:
    def __init__(self, project_service: CustomerProjectService, chat_service: ChatService) -> None:
        self.project_service = project_service
        self.chat_service = chat_service

    def build_exportable(
        self,
        project_id: str,
        options: CustomerProjectExportOptions | None = None,
    ) -> ExportableCustomerProject:
        options = options or CustomerProjectExportOptions()
        summary = self.project_service.assemble_summary(project_id)
        generated_at = utc_now_iso()
        conversations = tuple(self._conversation_summary(link.conversation_id, options) for link in summary.conversations)
        comparisons = tuple(self._comparison_summary(link, summary) for link in summary.comparisons)
        source_count = len(tuple(dict.fromkeys(source for comparison in comparisons for source in comparison.sources)))
        limitations = (
            "Report is generated from stored local project data only.",
            "No RAG, retrieval, OpenAI, or product comparison was run during export.",
            "Full source documents and full evidence chunks are not exported.",
        )
        return ExportableCustomerProject(
            report_title=sanitize_export_text(f"Customer Project Report: {summary.project.title}"),
            generated_at=generated_at,
            customer=_customer_for_privacy(summary, options.include_contact_details),
            project=summary.project,
            application_profile=summary.profile,
            deterministic_summary=sanitize_export_text(deterministic_summary_markdown(summary)),
            technical_risks=tuple(note for note in summary.notes if note.note_type == ProjectNoteType.TECHNICAL_RISK),
            open_questions=tuple(note for note in summary.notes if note.note_type == ProjectNoteType.OPEN_QUESTION),
            customer_requirements=tuple(note for note in summary.notes if note.note_type == ProjectNoteType.CUSTOMER_REQUIREMENT),
            internal_notes=tuple(note for note in summary.notes if note.note_type == ProjectNoteType.INTERNAL_NOTE),
            decisions=tuple(note for note in summary.notes if note.note_type == ProjectNoteType.DECISION),
            action_items=summary.action_items,
            linked_conversations=conversations,
            linked_comparisons=comparisons,
            limitations=limitations,
            missing_information=summary.missing_critical_information,
            source_count=source_count,
            include_contact_details=options.include_contact_details,
            include_full_conversation_transcripts=options.include_full_conversation_transcripts,
            metadata={
                "project_id": summary.project.id,
                "customer_id": summary.customer.id,
                "source_count": source_count,
            },
        )

    def export(
        self,
        report: ExportableCustomerProject,
        export_format: CustomerProjectExportFormat,
    ) -> CustomerProjectExportFile:
        generated_at = utc_now_iso()
        if export_format == CustomerProjectExportFormat.DOCX:
            content = export_docx(report)
            mime_type = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            extension = "docx"
            action_items_only = False
        elif export_format == CustomerProjectExportFormat.PDF:
            content = export_pdf(report)
            mime_type = "application/pdf"
            extension = "pdf"
            action_items_only = False
        elif export_format == CustomerProjectExportFormat.ACTIONS_CSV:
            content = export_action_items_csv(report)
            mime_type = "text/csv"
            extension = "csv"
            action_items_only = True
        else:
            raise CustomerProjectExportError("Unsupported customer project export format.")
        return CustomerProjectExportFile(
            filename=safe_project_report_filename(report.customer.name, report.project.title, extension, generated_at, action_items_only),
            mime_type=mime_type,
            content=content,
            format=export_format,
            generated_at=generated_at,
        )

    def _conversation_summary(
        self,
        conversation_id: str,
        options: CustomerProjectExportOptions,
    ) -> ExportedConversationSummary:
        try:
            conversation = self.chat_service.repository.get_conversation(conversation_id)
            if conversation is None:
                return _unavailable_conversation(conversation_id, "Linked conversation is no longer available.")
            messages = self.chat_service.load_conversation(conversation_id)
        except (ChatServiceError, RuntimeError):
            return _unavailable_conversation(conversation_id, "Linked conversation could not be loaded safely.")
        latest_user = next((message for message in reversed(messages) if message.role == "user"), None)
        latest_assistant = next((message for message in reversed(messages) if message.role == "assistant"), None)
        sources = tuple(dict.fromkeys(source for message in messages if message.answer for source in _sources_from_chat(message.answer.sources)))
        transcript = (
            tuple(
                ExportedConversationMessage(
                    role=sanitize_export_text(message.role),
                    content=sanitize_export_text(_message_public_content(message), 1600),
                    created_at=sanitize_export_text(message.timestamp),
                )
                for message in messages
            )
            if options.include_full_conversation_transcripts
            else ()
        )
        return ExportedConversationSummary(
            conversation_id=conversation_id,
            title=sanitize_export_text(conversation.title),
            created_at=sanitize_export_text(conversation.created_at),
            updated_at=sanitize_export_text(conversation.updated_at),
            message_count=len(messages),
            latest_user_preview=sanitize_export_text(latest_user.content if latest_user else "", 500) or "Not recorded",
            latest_assistant_preview=sanitize_export_text(_message_public_content(latest_assistant) if latest_assistant else "", 500) or "Not recorded",
            sources=sources,
            transcript=transcript,
        )

    def _comparison_summary(self, link: object, summary: ProjectSummary) -> ExportedComparisonSummary:
        metadata = getattr(link, "metadata", None)
        if getattr(link, "malformed_metadata", False) or not isinstance(metadata, dict):
            return ExportedComparisonSummary(
                title=sanitize_export_text(getattr(link, "title", "Linked comparison")),
                products=(),
                selected_criteria=(),
                generated_at=sanitize_export_text(getattr(link, "created_at", "")),
                recommendation_summary="Not available in saved data",
                recommendation_limitations="Not available in saved data",
                missing_information="Not available in saved data",
                unavailable_notice="Saved comparison metadata is malformed or unavailable.",
            )
        message = self._linked_message(getattr(link, "conversation_id", None), getattr(link, "message_id", None))
        sources = tuple(_sources_from_chat(message.answer.sources)) if message and message.answer else ()
        return ExportedComparisonSummary(
            title=sanitize_export_text(getattr(link, "title", "") or _comparison_title(metadata)),
            products=_string_tuple(metadata.get("products")),
            selected_criteria=_string_tuple(metadata.get("selected_criteria")),
            generated_at=sanitize_export_text(getattr(link, "created_at", "") or summary.project.updated_at),
            recommendation_summary=sanitize_export_text(_recommendation_field(metadata, "summary") or "Not available in saved data"),
            recommendation_limitations=sanitize_export_text(_recommendation_field(metadata, "limitations") or "Not available in saved data"),
            missing_information=sanitize_export_text(_recommendation_field(metadata, "missing_information") or "Not available in saved data"),
            structured_rows=_comparison_cells(metadata),
            sources=sources,
            structured_complete=bool(metadata.get("structured")),
            raw_answer_fallback_available=bool(metadata.get("raw_answer") or (message and message.content)),
            unavailable_notice="",
        )

    def _linked_message(self, conversation_id: str | None, message_id: str | None) -> ChatWorkspaceMessage | None:
        if not conversation_id or not message_id:
            return None
        try:
            messages = self.chat_service.load_conversation(conversation_id)
        except (ChatServiceError, RuntimeError):
            return None
        return next((message for message in messages if str(message.metadata.get("message_id") or "") == message_id), None)


def _customer_for_privacy(summary: ProjectSummary, include_contact_details: bool):
    customer = summary.customer
    if include_contact_details:
        return customer
    return replace(customer, email="", phone="")


def _unavailable_conversation(conversation_id: str, notice: str) -> ExportedConversationSummary:
    return ExportedConversationSummary(
        conversation_id=sanitize_export_text(conversation_id),
        title="Unavailable conversation",
        created_at="",
        updated_at="",
        message_count=0,
        latest_user_preview="Not available in saved data",
        latest_assistant_preview="Not available in saved data",
        unavailable_notice=notice,
    )


def _message_public_content(message: ChatWorkspaceMessage | None) -> str:
    if message is None:
        return ""
    if message.error:
        return sanitize_export_text(message.error.message)
    return sanitize_export_text(message.content)


def _sources_from_chat(sources: tuple[ChatSourceSummary, ...]) -> tuple[ExportedSourceSummary, ...]:
    return tuple(
        ExportedSourceSummary(
            citation_reference=sanitize_export_text(source.evidence_id),
            source_title=sanitize_export_text(source.source_name),
            pages=sanitize_export_text(source.pages),
            section=sanitize_export_text(source.section_title),
            excerpt=sanitize_export_text(source.excerpt, 700),
            evidence_status="Cited",
        )
        for source in sources
    )


def _string_tuple(value: object) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(sanitize_export_text(item) for item in value if sanitize_export_text(item))


def _recommendation_field(metadata: dict[str, object], field_name: str) -> str:
    recommendation = metadata.get("recommendation")
    if not isinstance(recommendation, dict):
        return ""
    return sanitize_export_text(recommendation.get(field_name, ""))


def _comparison_cells(metadata: dict[str, object]) -> tuple[ExportedComparisonCell, ...]:
    criteria_results = metadata.get("criteria_results")
    if not isinstance(criteria_results, list):
        return ()
    output: list[ExportedComparisonCell] = []
    for criterion in criteria_results:
        if not isinstance(criterion, dict):
            continue
        criterion_name = sanitize_export_text(criterion.get("criterion_name") or criterion.get("criterion_id") or "Criterion")
        values = criterion.get("product_values")
        if not isinstance(values, list):
            continue
        for value in values:
            if not isinstance(value, dict):
                continue
            output.append(
                ExportedComparisonCell(
                    criterion=criterion_name,
                    product=sanitize_export_text(value.get("product_name", "")),
                    value=sanitize_export_text(value.get("value", "")) or "Not found",
                    evidence_status=_evidence_status_label(value.get("evidence_status")),
                    citations=_string_tuple(value.get("citation_references")),
                    excerpt=sanitize_export_text(value.get("evidence_excerpt", ""), 700),
                    notes=sanitize_export_text(value.get("notes", ""), 300),
                )
            )
    return tuple(output)


def _evidence_status_label(value: object) -> str:
    for status, label in STATUS_LABELS.items():
        if getattr(status, "value", None) == value:
            return label
    return sanitize_export_text(value) or "Not found"


def _comparison_title(metadata: dict[str, object]) -> str:
    products = _string_tuple(metadata.get("products"))
    return f"Comparison: {', '.join(products)}" if products else "Linked Product Comparison"


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()
