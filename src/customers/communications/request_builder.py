from __future__ import annotations

from src.chat.service import ChatService
from src.chat.template_service import TemplateRequestBuilder
from src.customers.communications.models import (
    LANGUAGE_LABELS,
    TONE_LABELS,
    CommunicationContextOptions,
    CommunicationContextPreview,
    CommunicationDraftGenerationRequest,
    CommunicationDraftType,
    get_draft_type,
)
from src.customers.export.sanitization import sanitize_export_text
from src.customers.models import ACTION_STATUS_LABELS, NOTE_TYPE_LABELS, PROJECT_STATUS_LABELS, ProjectApplicationProfile, ProjectNoteType, ProjectSummary
from src.customers.service import CustomerProjectService
from src.rag.models import RAGRequest


class CommunicationRequestBuildError(ValueError):
    pass


class CommunicationRequestBuilder:
    def __init__(self, project_service: CustomerProjectService, chat_service: ChatService) -> None:
        self.project_service = project_service
        self.chat_service = chat_service
        self.template_builder = TemplateRequestBuilder()

    def build_context_preview(
        self,
        project_id: str,
        options: CommunicationContextOptions,
    ) -> CommunicationContextPreview:
        summary = self.project_service.assemble_summary(project_id)
        lines: list[str] = []
        included: list[str] = []
        excluded: list[str] = []

        def add_section(name: str, values: list[str], include: bool) -> None:
            if include and any(value.strip() for value in values):
                included.append(name)
                lines.append(f"{name}:")
                lines.extend(f"- {sanitize_export_text(value)}" for value in values if sanitize_export_text(value))
                lines.append("")
            else:
                excluded.append(name)

        profile = summary.profile or ProjectApplicationProfile(project_id=project_id)
        add_section("Customer name", [summary.customer.name], options.include_customer_name)
        add_section("Company", [summary.customer.company_name], options.include_company)
        add_section(
            "Project overview",
            [
                f"Project: {summary.project.title}",
                f"Status: {PROJECT_STATUS_LABELS[summary.project.status]}",
                f"Application: {summary.project.application or 'Not provided'}",
                f"Description: {summary.project.description or 'Not provided'}",
            ],
            True,
        )
        add_section(
            "Application profile",
            [
                f"Substrates: {profile.substrate_a or 'Not provided'} / {profile.substrate_b or 'Not provided'}",
                f"Application method: {profile.application_method or 'Not provided'}",
                f"Cure constraints: {profile.cure_constraints or 'Not provided'}",
                f"Service temperature: {profile.service_temperature or 'Not provided'}",
                f"Environmental exposure: {profile.environmental_exposure or 'Not provided'}",
                f"Production constraints: {profile.production_constraints or 'Not provided'}",
            ],
            options.include_application_profile,
        )
        add_section("Customer requirements", _notes(summary, ProjectNoteType.CUSTOMER_REQUIREMENT), options.include_customer_requirements)
        add_section("Technical risks", _notes(summary, ProjectNoteType.TECHNICAL_RISK), options.include_technical_risks)
        add_section("Open questions", _notes(summary, ProjectNoteType.OPEN_QUESTION), options.include_open_questions)
        add_section("Decisions", _notes(summary, ProjectNoteType.DECISION), options.include_decisions)
        add_section("Internal notes", _notes(summary, ProjectNoteType.INTERNAL_NOTE), options.include_internal_notes)
        add_section(
            "Action items",
            [f"{ACTION_STATUS_LABELS[item.status]}: {item.description}; due {item.due_date or 'not recorded'}" for item in summary.action_items],
            options.include_action_items,
        )
        add_section("Linked conversation summaries", self._conversation_lines(options.selected_conversation_ids), bool(options.selected_conversation_ids))
        add_section("Linked comparison summaries", self._comparison_lines(summary, options.selected_comparison_keys), bool(options.selected_comparison_keys))
        add_section("Additional user notes", [options.additional_user_notes], bool(options.additional_user_notes.strip()))
        if options.include_internal_notes:
            lines.append("Warning: Internal notes were explicitly included and may not be customer-safe.")
        context = "\n".join(lines).strip()
        if not context:
            raise CommunicationRequestBuildError("No project context was selected.")
        return CommunicationContextPreview(
            project_id=project_id,
            visible_context=sanitize_export_text(context, 8000),
            included_sections=tuple(included),
            excluded_sections=tuple(excluded),
            selected_conversation_ids=options.selected_conversation_ids,
            selected_comparison_keys=options.selected_comparison_keys,
        )

    def build_rag_request(self, request: CommunicationDraftGenerationRequest) -> tuple[RAGRequest, CommunicationContextPreview]:
        draft_type = get_draft_type(request.draft_type)
        context = self.build_context_preview(request.project_id, request.context_options)
        summary = self.project_service.assemble_summary(request.project_id)
        question = _draft_question(draft_type, request)
        template_result = self.template_builder.build(
            template_id="customer_email_draft",
            question=question,
            field_values={
                "customer_name": summary.customer.name if request.context_options.include_customer_name else "",
                "company": summary.customer.company_name if request.context_options.include_company else "",
                "customer_question": question,
                "desired_tone": TONE_LABELS[request.tone],
                "desired_length": "Concise but complete customer-ready draft",
                "sales_engineer_notes": sanitize_export_text(context.visible_context, 750),
            },
        )
        rag_query = (
            f"{template_result.rag_query}\n\n"
            "Visible project context selected by the user:\n"
            f"{context.visible_context}\n\n"
            "Customer communication grounding rules:\n"
            "- Do not include unsupported technical claims, warranties, certifications, cure conditions, pricing, quotations, or commitments.\n"
            "- Keep customer-facing prose separate from internal evidence notes.\n"
            "- If evidence is insufficient, say what cannot be established."
        )
        rag_request = RAGRequest(
            query=rag_query,
            top_k=5,
            fetch_k=20,
            language=LANGUAGE_LABELS[request.language],
            model=request.model,
            max_output_tokens=1400,
        )
        return rag_request, context

    def _conversation_lines(self, conversation_ids: tuple[str, ...]) -> list[str]:
        lines: list[str] = []
        for conversation_id in conversation_ids:
            try:
                conversation = self.chat_service.repository.get_conversation(conversation_id)
                messages = self.chat_service.load_conversation(conversation_id) if conversation else []
            except RuntimeError:
                lines.append(f"Conversation {conversation_id}: unavailable")
                continue
            if conversation is None:
                lines.append(f"Conversation {conversation_id}: unavailable")
                continue
            latest_user = next((message.content for message in reversed(messages) if message.role == "user"), "")
            latest_assistant = next((message.content for message in reversed(messages) if message.role == "assistant"), "")
            lines.append(f"{conversation.title}: latest user: {sanitize_export_text(latest_user, 300)}; latest assistant: {sanitize_export_text(latest_assistant, 300)}")
        return lines

    def _comparison_lines(self, summary: ProjectSummary, comparison_keys: tuple[str, ...]) -> list[str]:
        selected = set(comparison_keys)
        lines: list[str] = []
        for comparison in summary.comparisons:
            key = comparison_key(comparison.title, comparison.created_at)
            if key not in selected:
                continue
            metadata = comparison.metadata or {}
            recommendation = metadata.get("recommendation") if isinstance(metadata, dict) else None
            products = metadata.get("products") if isinstance(metadata, dict) else None
            product_text = ", ".join(str(product) for product in products) if isinstance(products, list) else "not available"
            summary_text = str(recommendation.get("summary") or "") if isinstance(recommendation, dict) else "not available"
            lines.append(f"{comparison.title}: products {product_text}; recommendation {sanitize_export_text(summary_text, 400)}")
        return lines


def comparison_key(title: str, created_at: str) -> str:
    return f"{title}|{created_at}"


def _notes(summary: ProjectSummary, note_type: ProjectNoteType) -> list[str]:
    return [f"{NOTE_TYPE_LABELS[note.note_type]}: {note.content}" for note in summary.notes if note.note_type == note_type]


def _draft_question(draft_type: CommunicationDraftType, request: CommunicationDraftGenerationRequest) -> str:
    return (
        f"Create a {draft_type.display_name} customer communication draft.\n"
        f"Language: {LANGUAGE_LABELS[request.language]}.\n"
        f"Tone: {TONE_LABELS[request.tone]}.\n"
        f"Expected output sections: {', '.join(draft_type.expected_output_sections)}.\n"
        "Use the visible project context selected by the user. Do not include unsupported technical claims, warranties, certifications, cure conditions, pricing, quotations, or commitments. "
        "Keep customer-facing prose separate from internal evidence notes. If evidence is insufficient, say what cannot be established."
    )
