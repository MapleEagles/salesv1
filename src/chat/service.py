from __future__ import annotations

from dataclasses import asdict

from src.chat.models import (
    ChatAnswerDisplay,
    ChatConversation,
    ChatErrorDisplay,
    ChatSourceSummary,
    ChatWorkspaceMessage,
    StoredChatMessage,
)
from src.chat.repository import ChatRepository, ChatRepositoryError


DEFAULT_CONVERSATION_TITLE = "New Conversation"
MAX_CONVERSATION_TITLE_LENGTH = 80


class ChatServiceError(RuntimeError):
    pass


class ChatValidationError(ValueError):
    pass


class ChatService:
    def __init__(self, repository: ChatRepository) -> None:
        self.repository = repository

    def initialize(self) -> None:
        self.repository.initialize()

    def create_new_conversation(self) -> ChatConversation:
        return self.repository.create_conversation(DEFAULT_CONVERSATION_TITLE)

    def list_conversations(self) -> list[ChatConversation]:
        return self.repository.list_conversations()

    def ensure_active_conversation(self, conversation_id: str | None) -> ChatConversation:
        if conversation_id:
            conversation = self.repository.get_conversation(conversation_id)
            if conversation:
                return conversation
        conversations = self.repository.list_conversations()
        if conversations:
            return conversations[0]
        return self.create_new_conversation()

    def load_conversation(self, conversation_id: str) -> list[ChatWorkspaceMessage]:
        if self.repository.get_conversation(conversation_id) is None:
            raise ChatServiceError("Chat conversation was not found.")
        return [message_from_stored(row) for row in self.repository.list_messages(conversation_id)]

    def append_user_message(self, conversation_id: str, question: str) -> ChatWorkspaceMessage:
        return self.append_user_message_with_metadata(conversation_id, question, None)

    def append_user_message_with_metadata(
        self,
        conversation_id: str,
        question: str,
        template_metadata: dict[str, object] | None,
    ) -> ChatWorkspaceMessage:
        cleaned = question.strip()
        if not cleaned:
            raise ChatValidationError("Chat message must not be blank.")
        existing_messages = self.repository.list_messages(conversation_id)
        metadata: dict[str, object] = {"request": cleaned}
        if template_metadata:
            metadata["template"] = template_metadata
        row = self.repository.add_message(conversation_id, "user", cleaned, metadata)
        conversation = self.repository.get_conversation(conversation_id)
        if conversation and conversation.title == DEFAULT_CONVERSATION_TITLE and not any(message.role == "user" for message in existing_messages):
            self.repository.rename_conversation(conversation_id, conversation_title_from_question(cleaned))
        return message_from_stored(row)

    def append_assistant_message(
        self,
        conversation_id: str,
        question: str,
        answer: ChatAnswerDisplay,
    ) -> ChatWorkspaceMessage:
        metadata = {
            "request": question,
            "answer": answer_to_metadata(answer),
        }
        if answer.template_metadata:
            metadata["template"] = answer.template_metadata
        row = self.repository.add_message(conversation_id, "assistant", answer.answer_text, metadata)
        return message_from_stored(row)

    def append_error_message(
        self,
        conversation_id: str,
        question: str,
        error_message: str,
        template_metadata: dict[str, object] | None = None,
    ) -> ChatWorkspaceMessage:
        metadata = {
            "request": question,
            "error": {"message": error_message},
        }
        if template_metadata:
            metadata["template"] = template_metadata
        row = self.repository.add_message(conversation_id, "assistant", error_message, metadata)
        return message_from_stored(row)

    def rename_conversation(self, conversation_id: str, title: str) -> ChatConversation:
        return self.repository.rename_conversation(conversation_id, validate_conversation_title(title))

    def clear_messages(self, conversation_id: str) -> list[ChatWorkspaceMessage]:
        self.repository.clear_messages(conversation_id)
        return []

    def delete_conversation(self, conversation_id: str) -> ChatConversation:
        self.repository.delete_conversation(conversation_id)
        return self.ensure_active_conversation(None)


def validate_conversation_title(title: str) -> str:
    cleaned = title.strip()
    if not cleaned:
        raise ChatValidationError("Conversation title must not be blank.")
    return truncate_title(cleaned)


def conversation_title_from_question(question: str) -> str:
    return truncate_title(question.strip() or DEFAULT_CONVERSATION_TITLE)


def truncate_title(title: str) -> str:
    if len(title) <= MAX_CONVERSATION_TITLE_LENGTH:
        return title
    return f"{title[: MAX_CONVERSATION_TITLE_LENGTH - 1].rstrip()}…"


def answer_to_metadata(answer: ChatAnswerDisplay) -> dict[str, object]:
    return {
        "answer_text": answer.answer_text,
        "cited_evidence_ids": list(answer.cited_evidence_ids),
        "unsupported_citation_ids": list(answer.unsupported_citation_ids),
        "insufficient_evidence": answer.insufficient_evidence,
        "model": answer.model,
        "finish_reason": answer.finish_reason,
        "sources": [asdict(source) for source in answer.sources],
        "retrieval_result_count": answer.retrieval_result_count,
        "included_evidence_count": answer.included_evidence_count,
        "context_character_count": answer.context_character_count,
    }


def message_from_stored(row: StoredChatMessage) -> ChatWorkspaceMessage:
    request = _string_value(row.metadata.get("request"))
    template_metadata = _dict_value(row.metadata.get("template"))
    answer = None
    error = None
    if row.role == "assistant":
        answer = answer_from_metadata(row.metadata.get("answer"), template_metadata)
        error = error_from_metadata(row.metadata.get("error"))
        if row.malformed_metadata:
            error = ChatErrorDisplay(message="Stored assistant metadata could not be read safely.")
    return ChatWorkspaceMessage(
        role=row.role,
        content=row.content,
        timestamp=row.created_at,
        request=request,
        answer=answer,
        error=error,
        metadata={
            "message_id": row.id,
            "sequence_number": row.sequence_number,
            "template": template_metadata,
        },
    )


def answer_from_metadata(value: object, template_metadata: dict[str, object] | None = None) -> ChatAnswerDisplay | None:
    if not isinstance(value, dict):
        return None
    try:
        sources_value = value.get("sources", [])
        sources = tuple(source_from_metadata(source) for source in sources_value if isinstance(source, dict))
        return ChatAnswerDisplay(
            answer_text=str(value.get("answer_text") or ""),
            cited_evidence_ids=tuple(str(item) for item in value.get("cited_evidence_ids", []) if item is not None),
            unsupported_citation_ids=tuple(str(item) for item in value.get("unsupported_citation_ids", []) if item is not None),
            insufficient_evidence=bool(value.get("insufficient_evidence")),
            model=str(value.get("model") or ""),
            finish_reason=_string_value(value.get("finish_reason")),
            sources=sources,
            retrieval_result_count=int(value.get("retrieval_result_count") or 0),
            included_evidence_count=int(value.get("included_evidence_count") or 0),
            context_character_count=int(value.get("context_character_count") or 0),
            template_metadata=template_metadata or _dict_value(value.get("template")),
        )
    except (TypeError, ValueError):
        return None


def source_from_metadata(value: dict[str, object]) -> ChatSourceSummary:
    return ChatSourceSummary(
        evidence_id=str(value.get("evidence_id") or ""),
        source_name=str(value.get("source_name") or ""),
        document_id=str(value.get("document_id") or ""),
        section_id=str(value.get("section_id") or ""),
        chunk_id=str(value.get("chunk_id") or ""),
        section_title=str(value.get("section_title") or ""),
        pages=str(value.get("pages") or ""),
        category=str(value.get("category") or ""),
        final_score=_optional_float(value.get("final_score")),
        vector_score=_optional_float(value.get("vector_score")),
        title_score=_optional_float(value.get("title_score")),
        excerpt=str(value.get("excerpt") or ""),
    )


def error_from_metadata(value: object) -> ChatErrorDisplay | None:
    if not isinstance(value, dict):
        return None
    message = _string_value(value.get("message"))
    return ChatErrorDisplay(message=message) if message else None


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _string_value(value: object) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text else None


def _dict_value(value: object) -> dict[str, object]:
    return value if isinstance(value, dict) else {}
