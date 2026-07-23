from __future__ import annotations

from pathlib import Path

import pytest

from src.chat.models import ChatAnswerDisplay, ChatSourceSummary
from src.chat.repository import ChatRepository
from src.chat.service import (
    DEFAULT_CONVERSATION_TITLE,
    ChatService,
    ChatValidationError,
    answer_to_metadata,
    conversation_title_from_question,
)


def test_first_user_message_sets_deterministic_unicode_title(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    conversation = service.create_new_conversation()

    service.append_user_message(conversation.id, "  胶粘剂失效原因是什么？  ")

    assert service.repository.get_conversation(conversation.id).title == "胶粘剂失效原因是什么？"


def test_long_title_is_truncated_safely() -> None:
    title = conversation_title_from_question("A" * 120)

    assert len(title) == 80
    assert title.endswith("…")


def test_blank_rename_is_rejected(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    conversation = service.create_new_conversation()

    with pytest.raises(ChatValidationError):
        service.rename_conversation(conversation.id, "   ")


def test_ensure_active_conversation_creates_when_empty(tmp_path: Path) -> None:
    service = make_service(tmp_path)

    conversation = service.ensure_active_conversation(None)

    assert conversation.title == DEFAULT_CONVERSATION_TITLE


def test_assistant_metadata_survives_round_trip(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    conversation = service.create_new_conversation()
    answer = make_answer()

    service.append_assistant_message(conversation.id, "question", answer)
    loaded = service.load_conversation(conversation.id)

    assert loaded[0].answer == answer
    assert loaded[0].content == answer.answer_text


def test_template_metadata_survives_round_trip(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    conversation = service.create_new_conversation()
    metadata = {
        "template_id": "product_recommendation",
        "template_name": "Product Recommendation",
        "template_inputs": {"Substrate/material A": "PET"},
        "output_sections": ["Recommended Product or Product Family"],
        "display_mode": "sales_answer_template",
    }
    answer = make_answer()
    answer = ChatAnswerDisplay(
        answer.answer_text,
        answer.cited_evidence_ids,
        answer.unsupported_citation_ids,
        answer.insufficient_evidence,
        answer.model,
        answer.finish_reason,
        answer.sources,
        answer.retrieval_result_count,
        answer.included_evidence_count,
        answer.context_character_count,
        metadata,
    )

    service.append_user_message_with_metadata(conversation.id, "question", metadata)
    service.append_assistant_message(conversation.id, "question", answer)
    loaded = service.load_conversation(conversation.id)

    assert loaded[0].metadata["template"]["template_id"] == "product_recommendation"
    assert loaded[1].answer.template_metadata["template_name"] == "Product Recommendation"


def test_comparison_metadata_survives_chat_round_trip(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    conversation = service.create_new_conversation()
    metadata = {
        "display_mode": "product_comparison_workspace",
        "products": ["A", "B"],
        "selected_criteria": ["viscosity"],
        "structured": True,
    }
    answer = make_answer()
    answer = ChatAnswerDisplay(
        answer.answer_text,
        answer.cited_evidence_ids,
        answer.unsupported_citation_ids,
        answer.insufficient_evidence,
        answer.model,
        answer.finish_reason,
        answer.sources,
        answer.retrieval_result_count,
        answer.included_evidence_count,
        answer.context_character_count,
        metadata,
    )

    service.append_user_message_with_metadata(conversation.id, "Compare A and B", metadata)
    service.append_assistant_message(conversation.id, "Compare A and B", answer)
    loaded = service.load_conversation(conversation.id)

    assert loaded[0].metadata["template"]["display_mode"] == "product_comparison_workspace"
    assert loaded[1].answer.template_metadata["products"] == ["A", "B"]


def test_messages_survive_service_recreation(tmp_path: Path) -> None:
    database_path = tmp_path / "database" / "test.db"
    service = ChatService(ChatRepository(database_path))
    conversation = service.create_new_conversation()
    service.append_user_message(conversation.id, "question")

    recreated = ChatService(ChatRepository(database_path))
    loaded = recreated.load_conversation(conversation.id)

    assert loaded[0].content == "question"


def test_loading_conversation_does_not_invoke_rag(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    conversation = service.create_new_conversation()
    service.append_assistant_message(conversation.id, "question", make_answer())

    loaded = service.load_conversation(conversation.id)

    assert loaded[0].answer.answer_text == "Grounded answer [E1]."


def test_malformed_assistant_metadata_is_safe(tmp_path: Path) -> None:
    repository = ChatRepository(tmp_path / "database" / "test.db")
    service = ChatService(repository)
    conversation = service.create_new_conversation()
    row = repository.add_message(conversation.id, "assistant", "answer", answer_to_metadata(make_answer()))
    from src.database import connect_database

    with connect_database(repository.database_path) as connection:
        connection.execute("UPDATE chat_messages SET metadata_json = ? WHERE id = ?", ("{bad", row.id))
        connection.commit()

    loaded = service.load_conversation(conversation.id)

    assert loaded[0].error.message == "Stored assistant metadata could not be read safely."


def test_delete_active_conversation_returns_valid_replacement(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    first = service.create_new_conversation()
    second = service.create_new_conversation()

    replacement = service.delete_conversation(first.id)

    assert replacement.id == second.id


def make_service(tmp_path: Path) -> ChatService:
    return ChatService(ChatRepository(tmp_path / "database" / "test.db"))


def make_answer() -> ChatAnswerDisplay:
    source = ChatSourceSummary(
        evidence_id="E1",
        source_name="file.pdf",
        document_id="doc-1",
        section_id="sec-1",
        chunk_id="chunk-1",
        section_title="Bonding",
        pages="1-2",
        category="technical",
        final_score=0.82,
        vector_score=0.8,
        title_score=0.1,
        excerpt="Evidence excerpt.",
    )
    return ChatAnswerDisplay(
        answer_text="Grounded answer [E1].",
        cited_evidence_ids=("E1",),
        unsupported_citation_ids=(),
        insufficient_evidence=False,
        model="gpt-test",
        finish_reason="stop",
        sources=(source,),
        retrieval_result_count=1,
        included_evidence_count=1,
        context_character_count=100,
    )
