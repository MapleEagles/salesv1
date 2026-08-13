from __future__ import annotations

from collections.abc import MutableMapping
from datetime import UTC, datetime

from src.chat.models import ChatAnswerDisplay, ChatErrorDisplay, ChatWorkspaceMessage, ChatWorkspaceReadiness


CHAT_MESSAGES_KEY = "chat_workspace_messages"
CHAT_IN_PROGRESS_KEY = "chat_workspace_in_progress"
CHAT_LAST_ERROR_KEY = "chat_workspace_last_error"
CHAT_ACTIVE_CONVERSATION_ID_KEY = "chat_workspace_active_conversation_id"


def initialize_chat_workspace_state(state: MutableMapping[str, object]) -> None:
    state.setdefault(CHAT_MESSAGES_KEY, [])
    state.setdefault(CHAT_IN_PROGRESS_KEY, False)
    state.setdefault(CHAT_LAST_ERROR_KEY, None)
    state.setdefault(CHAT_ACTIVE_CONVERSATION_ID_KEY, None)


def clear_chat_workspace_state(state: MutableMapping[str, object]) -> None:
    state[CHAT_MESSAGES_KEY] = []
    state[CHAT_IN_PROGRESS_KEY] = False
    state[CHAT_LAST_ERROR_KEY] = None


def normalize_chat_question(question: str) -> str:
    cleaned = question.strip()
    if not cleaned:
        raise ValueError("Enter a question before running grounded chat.")
    return cleaned


def append_user_message(state: MutableMapping[str, object], question: str) -> ChatWorkspaceMessage:
    message = ChatWorkspaceMessage(role="user", content=question, request=question, timestamp=utc_now_iso())
    _messages(state).append(message)
    return message


def append_assistant_message(
    state: MutableMapping[str, object],
    question: str,
    answer: ChatAnswerDisplay,
) -> ChatWorkspaceMessage:
    message = ChatWorkspaceMessage(
        role="assistant",
        content=answer.answer_text,
        request=question,
        answer=answer,
        timestamp=utc_now_iso(),
        metadata={
            "model": answer.model,
            "sources": len(answer.sources),
            "insufficient_evidence": answer.insufficient_evidence,
        },
    )
    _messages(state).append(message)
    state[CHAT_LAST_ERROR_KEY] = None
    return message


def append_error_message(state: MutableMapping[str, object], question: str, error_message: str) -> ChatWorkspaceMessage:
    message = ChatWorkspaceMessage(
        role="assistant",
        content=error_message,
        request=question,
        error=ChatErrorDisplay(message=error_message),
        timestamp=utc_now_iso(),
    )
    _messages(state).append(message)
    state[CHAT_LAST_ERROR_KEY] = error_message
    return message


def evaluate_chat_workspace_readiness(
    *,
    vector_count: int,
    api_configured: bool,
    generation_model: str | None,
    embedding_model: str | None,
    generation_provider: str = "openai",
    embedding_provider: str = "openai",
) -> ChatWorkspaceReadiness:
    messages: list[str] = []
    generation_provider = generation_provider.strip().lower()
    embedding_provider = embedding_provider.strip().lower()
    if vector_count <= 0:
        messages.append("The active vector collection is unavailable or empty. Build the vector index first.")
    if (generation_provider == "openai" or embedding_provider == "openai") and not api_configured:
        messages.append("OPENAI_API_KEY is not configured.")
    if not generation_model or not generation_model.strip():
        messages.append("Configured generation model is not configured.")
    if not embedding_model or not embedding_model.strip():
        messages.append("Configured embedding model is not configured.")
    return ChatWorkspaceReadiness(can_submit=not messages, messages=tuple(messages))


def _messages(state: MutableMapping[str, object]) -> list[ChatWorkspaceMessage]:
    initialize_chat_workspace_state(state)
    messages = state[CHAT_MESSAGES_KEY]
    if not isinstance(messages, list):
        raise TypeError("chat workspace messages state must be a list.")
    return messages


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()
