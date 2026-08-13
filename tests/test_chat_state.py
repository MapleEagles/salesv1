from __future__ import annotations

import pytest

from src.chat.models import ChatAnswerDisplay
from src.chat.state import (
    CHAT_IN_PROGRESS_KEY,
    CHAT_LAST_ERROR_KEY,
    CHAT_MESSAGES_KEY,
    append_assistant_message,
    append_error_message,
    append_user_message,
    clear_chat_workspace_state,
    evaluate_chat_workspace_readiness,
    initialize_chat_workspace_state,
    normalize_chat_question,
)


def test_initialize_chat_state_uses_required_keys() -> None:
    state: dict[str, object] = {}

    initialize_chat_workspace_state(state)

    assert state[CHAT_MESSAGES_KEY] == []
    assert state[CHAT_IN_PROGRESS_KEY] is False
    assert state[CHAT_LAST_ERROR_KEY] is None


def test_clear_chat_workspace_state_only_resets_chat_keys() -> None:
    state: dict[str, object] = {
        CHAT_MESSAGES_KEY: ["message"],
        CHAT_IN_PROGRESS_KEY: True,
        CHAT_LAST_ERROR_KEY: "error",
        "other_page_state": "preserved",
    }

    clear_chat_workspace_state(state)

    assert state[CHAT_MESSAGES_KEY] == []
    assert state[CHAT_IN_PROGRESS_KEY] is False
    assert state[CHAT_LAST_ERROR_KEY] is None
    assert state["other_page_state"] == "preserved"


def test_normalize_question_rejects_blank_and_preserves_unicode() -> None:
    with pytest.raises(ValueError):
        normalize_chat_question("  \n ")

    assert normalize_chat_question("  胶粘剂失效原因？  ") == "胶粘剂失效原因？"


def test_append_messages_keep_request_and_answer() -> None:
    state: dict[str, object] = {}
    answer = ChatAnswerDisplay("answer [E1]", ("E1",), (), False, "gpt-test", "stop", (), 1, 1, 20)

    append_user_message(state, "question")
    append_assistant_message(state, "question", answer)

    messages = state[CHAT_MESSAGES_KEY]
    assert len(messages) == 2
    assert messages[0].role == "user"
    assert messages[1].role == "assistant"
    assert messages[1].answer == answer


def test_error_message_sets_last_error() -> None:
    state: dict[str, object] = {}

    append_error_message(state, "question", "sanitized error")

    assert state[CHAT_LAST_ERROR_KEY] == "sanitized error"
    assert state[CHAT_MESSAGES_KEY][0].error.message == "sanitized error"


def test_readiness_blocks_missing_index_or_config() -> None:
    readiness = evaluate_chat_workspace_readiness(
        vector_count=0,
        api_configured=False,
        generation_model="",
        embedding_model=None,
        generation_provider="openai",
        embedding_provider="openai",
    )

    assert readiness.can_submit is False
    assert len(readiness.messages) == 4


def test_readiness_allows_configured_non_empty_index() -> None:
    readiness = evaluate_chat_workspace_readiness(
        vector_count=10,
        api_configured=True,
        generation_model="gpt-test",
        embedding_model="embedding-test",
        generation_provider="openai",
        embedding_provider="openai",
    )

    assert readiness.can_submit is True
    assert readiness.messages == ()


def test_readiness_ollama_mode_does_not_require_openai_api_key() -> None:
    readiness = evaluate_chat_workspace_readiness(
        vector_count=10,
        api_configured=False,
        generation_model="qwen3:14b",
        embedding_model="bge-m3:latest",
        generation_provider="ollama",
        embedding_provider="ollama",
    )

    assert readiness.can_submit is True
    assert readiness.messages == ()
