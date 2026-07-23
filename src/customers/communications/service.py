from __future__ import annotations

import re
from dataclasses import replace

from src.chat.presentation import build_chat_answer_display
from src.customers.communications.models import (
    LANGUAGE_LABELS,
    TONE_LABELS,
    CommunicationContextOptions,
    CommunicationDraft,
    CommunicationDraftGenerationRequest,
    CommunicationDraftStatus,
    CommunicationGenerationMode,
    CommunicationLanguage,
    CommunicationSource,
    CommunicationTone,
    get_draft_type,
)
from src.customers.communications.repository import CommunicationDraftRepository
from src.customers.communications.request_builder import CommunicationRequestBuilder
from src.customers.export.sanitization import sanitize_export_text
from src.rag.service import AnswerGenerationStageError, PromptBuildStageError, RAGService, RetrievalStageError


MAX_TITLE_LENGTH = 160
MAX_SUBJECT_LENGTH = 240
MAX_BODY_LENGTH = 12000


class CommunicationDraftServiceError(RuntimeError):
    pass


class CommunicationDraftValidationError(ValueError):
    pass


class CommunicationDraftService:
    def __init__(
        self,
        repository: CommunicationDraftRepository,
        request_builder: CommunicationRequestBuilder,
        rag_service: RAGService,
    ) -> None:
        self.repository = repository
        self.request_builder = request_builder
        self.rag_service = rag_service

    def initialize(self) -> None:
        self.repository.initialize()

    def list_drafts(self, project_id: str) -> list[CommunicationDraft]:
        return self.repository.list_by_project(project_id)

    def get_draft(self, draft_id: str) -> CommunicationDraft | None:
        return self.repository.get(draft_id)

    def preview_context(self, project_id: str, options: CommunicationContextOptions):
        return self.request_builder.build_context_preview(project_id, options)

    def generate_draft(self, request: CommunicationDraftGenerationRequest) -> CommunicationDraft:
        draft_type = get_draft_type(request.draft_type)
        try:
            rag_request, context = self.request_builder.build_rag_request(request)
            result = self.rag_service.run(rag_request)
        except (RetrievalStageError, PromptBuildStageError, AnswerGenerationStageError) as exc:
            raise CommunicationDraftServiceError(sanitize_export_text(exc.__cause__ or exc)) from exc
        except (RuntimeError, ValueError) as exc:
            raise CommunicationDraftServiceError(sanitize_export_text(exc)) from exc
        display = build_chat_answer_display(result)
        subject, body = split_subject_and_body(display.answer_text, draft_type.display_name)
        source_metadata = {
            "sources": [
                {
                    "citation_marker": source.evidence_id,
                    "source_title": source.source_name,
                    "pages": source.pages,
                    "section": source.section_title,
                    "excerpt": source.excerpt,
                    "evidence_status": "Cited",
                }
                for source in display.sources
            ],
            "cited_evidence_ids": list(display.cited_evidence_ids),
            "insufficient_evidence": display.insufficient_evidence,
            "model": display.model,
        }
        context_metadata = {
            "included_sections": list(context.included_sections),
            "excluded_sections": list(context.excluded_sections),
            "selected_conversation_ids": list(context.selected_conversation_ids),
            "selected_comparison_keys": list(context.selected_comparison_keys),
            "visible_context": context.visible_context,
        }
        return self.repository.create(
            project_id=request.project_id,
            draft_type=draft_type.id,
            title=validate_text(f"{draft_type.display_name} - {subject}", "Draft title", MAX_TITLE_LENGTH),
            subject=validate_text(subject, "Subject", MAX_SUBJECT_LENGTH),
            body=validate_text(body, "Body", MAX_BODY_LENGTH),
            language=request.language,
            tone=request.tone,
            status=CommunicationDraftStatus.DRAFT,
            generation_mode=CommunicationGenerationMode.GENERATED,
            source_metadata=source_metadata,
            context_metadata=context_metadata,
        )

    def create_manual_draft(
        self,
        *,
        project_id: str,
        draft_type: str,
        title: str,
        subject: str,
        body: str,
        language: CommunicationLanguage,
        tone: CommunicationTone,
    ) -> CommunicationDraft:
        get_draft_type(draft_type)
        return self.repository.create(
            project_id=project_id,
            draft_type=draft_type,
            title=validate_text(title, "Draft title", MAX_TITLE_LENGTH),
            subject=validate_text(subject, "Subject", MAX_SUBJECT_LENGTH),
            body=validate_text(body, "Body", MAX_BODY_LENGTH),
            language=language,
            tone=tone,
            status=CommunicationDraftStatus.DRAFT,
            generation_mode=CommunicationGenerationMode.MANUAL,
            source_metadata={},
            context_metadata={"manual": True},
        )

    def update_draft(
        self,
        draft_id: str,
        *,
        title: str,
        subject: str,
        body: str,
        language: CommunicationLanguage,
        tone: CommunicationTone,
        status: CommunicationDraftStatus,
    ) -> CommunicationDraft:
        draft = self.repository.get(draft_id)
        if draft is None:
            raise CommunicationDraftServiceError("Communication draft was not found.")
        generation_mode = draft.generation_mode
        if generation_mode == CommunicationGenerationMode.GENERATED and (
            title.strip() != draft.title or subject.strip() != draft.subject or body.strip() != draft.body
        ):
            generation_mode = CommunicationGenerationMode.EDITED_GENERATED
        return self.repository.update(
            draft_id,
            title=validate_text(title, "Draft title", MAX_TITLE_LENGTH),
            subject=validate_text(subject, "Subject", MAX_SUBJECT_LENGTH),
            body=validate_text(body, "Body", MAX_BODY_LENGTH),
            language=language,
            tone=tone,
            status=status,
            generation_mode=generation_mode,
            source_metadata=draft.source_metadata,
            context_metadata=draft.context_metadata,
        )

    def duplicate_draft(self, draft_id: str) -> CommunicationDraft:
        draft = self.repository.get(draft_id)
        if draft is None:
            raise CommunicationDraftServiceError("Communication draft was not found.")
        return self.repository.create(
            project_id=draft.project_id,
            draft_type=draft.draft_type,
            title=validate_text(f"Copy of {draft.title}", "Draft title", MAX_TITLE_LENGTH),
            subject=draft.subject,
            body=draft.body,
            language=draft.language,
            tone=draft.tone,
            status=CommunicationDraftStatus.DRAFT,
            generation_mode=draft.generation_mode,
            source_metadata=draft.source_metadata,
            context_metadata=draft.context_metadata,
        )

    def archive_draft(self, draft_id: str) -> CommunicationDraft:
        draft = self.repository.get(draft_id)
        if draft is None:
            raise CommunicationDraftServiceError("Communication draft was not found.")
        return self.repository.update(
            draft_id,
            title=draft.title,
            subject=draft.subject,
            body=draft.body,
            language=draft.language,
            tone=draft.tone,
            status=CommunicationDraftStatus.ARCHIVED,
            generation_mode=draft.generation_mode,
            source_metadata=draft.source_metadata,
            context_metadata=draft.context_metadata,
        )

    def delete_draft(self, draft_id: str) -> None:
        self.repository.delete(draft_id)


def split_subject_and_body(answer_text: str, fallback_subject: str) -> tuple[str, str]:
    text = sanitize_export_text(answer_text)
    subject_match = re.search(r"(?im)^\s*(?:#+\s*)?Subject\s*[:：]\s*(.+)$", text)
    subject = subject_match.group(1).strip() if subject_match else fallback_subject
    body = re.sub(r"(?im)^\s*(?:#+\s*)?Subject\s*[:：].*$", "", text).strip()
    body = re.sub(r"(?im)^\s*(?:#+\s*)?(?:Email Body|Body)\s*[:：]?\s*$", "", body).strip()
    return sanitize_export_text(subject, MAX_SUBJECT_LENGTH), sanitize_export_text(body or text, MAX_BODY_LENGTH)


def validate_text(value: str, label: str, limit: int) -> str:
    cleaned = sanitize_export_text(value)
    if not cleaned:
        raise CommunicationDraftValidationError(f"{label} must not be blank.")
    if len(cleaned) > limit:
        raise CommunicationDraftValidationError(f"{label} is too long.")
    return cleaned


def draft_sources(draft: CommunicationDraft) -> tuple[CommunicationSource, ...]:
    raw_sources = draft.source_metadata.get("sources")
    if not isinstance(raw_sources, list):
        return ()
    sources: list[CommunicationSource] = []
    for item in raw_sources:
        if not isinstance(item, dict):
            continue
        sources.append(
            CommunicationSource(
                citation_marker=sanitize_export_text(item.get("citation_marker", "")),
                source_title=sanitize_export_text(item.get("source_title", "")),
                pages=sanitize_export_text(item.get("pages", "")),
                section=sanitize_export_text(item.get("section", "")),
                excerpt=sanitize_export_text(item.get("excerpt", ""), 700),
                evidence_status=sanitize_export_text(item.get("evidence_status", "")),
                linked_conversation_id=sanitize_export_text(item.get("linked_conversation_id", "")),
                linked_comparison_title=sanitize_export_text(item.get("linked_comparison_title", "")),
            )
        )
    return tuple(sources)


def language_labels() -> dict[str, CommunicationLanguage]:
    return {label: value for value, label in LANGUAGE_LABELS.items()}


def tone_labels() -> dict[str, CommunicationTone]:
    return {label: value for value, label in TONE_LABELS.items()}
