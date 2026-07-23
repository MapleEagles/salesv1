from __future__ import annotations

from pathlib import Path

from src.chat.repository import ChatRepository
from src.database import connect_database, initialize_database


def test_chat_tables_created_and_existing_data_preserved(tmp_path: Path) -> None:
    database_path = tmp_path / "database" / "test.db"
    initialize_database(database_path)
    with connect_database(database_path) as connection:
        connection.execute(
            """
            INSERT INTO documents (
                id, file_name, relative_path, category, file_size_bytes, modified_at, file_hash,
                parse_status, discovered_at, last_seen_at, created_at, updated_at
            )
            VALUES ('doc-1', 'file.pdf', 'file.pdf', 'uncategorized', 1, 't', 'h', 'not_parsed', 't', 't', 't', 't')
            """
        )
        connection.commit()

    initialize_database(database_path)

    with connect_database(database_path) as connection:
        tables = {row["name"] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()}
        document = connection.execute("SELECT file_name FROM documents WHERE id = 'doc-1'").fetchone()

    assert {"chat_conversations", "chat_messages"}.issubset(tables)
    assert document["file_name"] == "file.pdf"


def test_chat_messages_schema_declares_conversation_foreign_key(tmp_path: Path) -> None:
    database_path = tmp_path / "database" / "test.db"
    initialize_database(database_path)

    with connect_database(database_path) as connection:
        foreign_keys = connection.execute("PRAGMA foreign_key_list(chat_messages)").fetchall()

    assert any(row["table"] == "chat_conversations" and row["from"] == "conversation_id" and row["to"] == "id" for row in foreign_keys)


def test_repository_create_list_get_rename_delete_conversation(tmp_path: Path) -> None:
    repository = ChatRepository(tmp_path / "database" / "test.db")
    first = repository.create_conversation("First")
    second = repository.create_conversation("Second")

    assert repository.get_conversation(first.id) == first
    assert repository.list_conversations()[0].id == second.id

    renamed = repository.rename_conversation(first.id, "Renamed")
    assert renamed.title == "Renamed"

    repository.delete_conversation(first.id)
    assert repository.get_conversation(first.id) is None


def test_repository_adds_lists_and_clears_messages_in_sequence_order(tmp_path: Path) -> None:
    repository = ChatRepository(tmp_path / "database" / "test.db")
    conversation = repository.create_conversation("Chat")

    second = repository.add_message(conversation.id, "assistant", "answer", {"answer": {"model": "gpt-test"}})
    first = repository.add_message(conversation.id, "user", "question", {"request": "question"})

    messages = repository.list_messages(conversation.id)
    assert [message.id for message in messages] == [second.id, first.id]
    assert [message.sequence_number for message in messages] == [1, 2]

    repository.clear_messages(conversation.id)
    assert repository.list_messages(conversation.id) == []


def test_deleting_conversation_removes_associated_messages(tmp_path: Path) -> None:
    repository = ChatRepository(tmp_path / "database" / "test.db")
    conversation = repository.create_conversation("Chat")
    repository.add_message(conversation.id, "user", "question")

    repository.delete_conversation(conversation.id)

    assert repository.list_messages(conversation.id) == []


def test_malformed_metadata_is_marked_and_does_not_crash_read(tmp_path: Path) -> None:
    repository = ChatRepository(tmp_path / "database" / "test.db")
    conversation = repository.create_conversation("Chat")
    message = repository.add_message(conversation.id, "assistant", "answer", {"answer": {"model": "gpt-test"}})
    with connect_database(repository.database_path) as connection:
        connection.execute("UPDATE chat_messages SET metadata_json = ? WHERE id = ?", ("{not-json", message.id))
        connection.commit()

    loaded = repository.list_messages(conversation.id)

    assert loaded[0].malformed_metadata is True
    assert loaded[0].metadata == {}
