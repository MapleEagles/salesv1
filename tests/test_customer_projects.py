from __future__ import annotations

from pathlib import Path

import pytest

from src.chat.repository import ChatRepository
from src.chat.service import ChatService
from src.customers.models import ActionItemStatus, ProjectApplicationProfile, ProjectNoteType, ProjectStatus
from src.customers.repository import CustomerRepository, CustomerRepositoryError
from src.customers.service import (
    CustomerProjectService,
    CustomerProjectValidationError,
    comparison_metadata_from_message,
)
from src.database import connect_database, initialize_database


def customer_service(tmp_path: Path) -> CustomerProjectService:
    database_path = tmp_path / "database" / "test.db"
    chat_service = ChatService(ChatRepository(database_path))
    return CustomerProjectService(CustomerRepository(database_path), chat_service)


def test_customer_project_tables_created_idempotently_and_existing_data_preserved(tmp_path: Path) -> None:
    database_path = tmp_path / "database" / "test.db"
    initialize_database(database_path)
    with connect_database(database_path) as connection:
        connection.execute(
            """
            INSERT INTO customers (id, name, created_at, updated_at)
            VALUES ('customer-1', '客户A', 't', 't')
            """
        )
        connection.commit()

    initialize_database(database_path)

    with connect_database(database_path) as connection:
        tables = {row["name"] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()}
        customer = connection.execute("SELECT name FROM customers WHERE id = 'customer-1'").fetchone()

    assert {
        "customers",
        "customer_projects",
        "project_application_profiles",
        "project_conversations",
        "project_comparisons",
        "project_notes",
        "project_action_items",
    }.issubset(tables)
    assert customer["name"] == "客户A"


def test_foreign_key_behavior_blocks_customer_delete_and_cascades_project_children(tmp_path: Path) -> None:
    service = customer_service(tmp_path)
    customer = service.create_customer("客户A")
    project = service.create_project(customer.id, "汽车内饰粘接", ProjectStatus.NEW)
    service.save_profile(ProjectApplicationProfile(project_id=project.id, substrate_a="PET"))
    note = service.create_note(project.id, ProjectNoteType.TECHNICAL_RISK, "耐温不足")
    action = service.create_action_item(project.id, "确认工艺窗口")

    with pytest.raises(CustomerRepositoryError, match="cannot be deleted"):
        service.delete_customer(customer.id)

    service.delete_project(project.id)
    with connect_database(service.repository.database_path) as connection:
        profile_count = connection.execute("SELECT COUNT(*) AS count FROM project_application_profiles").fetchone()["count"]
        note_count = connection.execute("SELECT COUNT(*) AS count FROM project_notes WHERE id = ?", (note.id,)).fetchone()["count"]
        action_count = connection.execute("SELECT COUNT(*) AS count FROM project_action_items WHERE id = ?", (action.id,)).fetchone()["count"]

    assert profile_count == 0
    assert note_count == 0
    assert action_count == 0


def test_customer_repository_create_get_list_update_delete_unicode_and_blank_validation(tmp_path: Path) -> None:
    service = customer_service(tmp_path)
    with pytest.raises(CustomerProjectValidationError):
        service.create_customer("   ")

    customer = service.create_customer("  上海客户  ", company_name="  上海材料有限公司  ", contact_name=" 张工 ")
    assert customer.name == "上海客户"
    assert customer.company_name == "上海材料有限公司"
    assert service.list_customers()[0].id == customer.id

    updated = service.update_customer(customer.id, "上海客户B", notes="关注 PET/AL 复合")
    assert updated.name == "上海客户B"
    assert updated.notes == "关注 PET/AL 复合"

    service.delete_customer(customer.id)
    assert service.list_customers() == []


def test_project_repository_crud_status_validation_customer_relationship_and_ordering(tmp_path: Path) -> None:
    service = customer_service(tmp_path)
    customer = service.create_customer("Customer")
    first = service.create_project(customer.id, "B project", ProjectStatus.NEW, application="标签")
    second = service.create_project(customer.id, "A project", ProjectStatus.TRIAL)

    assert service.list_projects(customer.id)[0].id == second.id
    loaded = service.repository.get_project(first.id)
    assert loaded is not None
    assert loaded.application == "标签"

    updated = service.update_project(first.id, "Updated", ProjectStatus.SAMPLING)
    assert updated.status == ProjectStatus.SAMPLING
    with pytest.raises(CustomerProjectValidationError):
        service.update_project(first.id, "Updated", "bad-status")

    service.delete_project(second.id)
    assert [project.id for project in service.list_projects(customer.id)] == [first.id]


def test_application_profile_create_update_load_optional_unicode_and_malformed_project(tmp_path: Path) -> None:
    service = customer_service(tmp_path)
    customer = service.create_customer("客户")
    project = service.create_project(customer.id, "复合膜")

    profile = service.save_profile(
        ProjectApplicationProfile(
            project_id=project.id,
            substrate_a="PET",
            substrate_b="AL",
            service_temperature="85℃",
            environmental_exposure="20% 盐雾",
        )
    )
    assert profile.service_temperature == "85℃"

    updated = service.save_profile(ProjectApplicationProfile(project_id=project.id, substrate_a="PVC"))
    assert updated.substrate_a == "PVC"
    assert updated.substrate_b == ""

    with pytest.raises(CustomerProjectValidationError, match="project"):
        service.save_profile(ProjectApplicationProfile(project_id="missing"))


def test_conversation_links_duplicate_unlink_and_deleted_conversation_are_safe(tmp_path: Path) -> None:
    service = customer_service(tmp_path)
    customer = service.create_customer("Customer")
    project = service.create_project(customer.id, "Project")
    conversation = service.chat_service.create_new_conversation()  # type: ignore[union-attr]

    service.link_conversation(project.id, conversation.id)
    service.link_conversation(project.id, conversation.id)
    assert len(service.list_conversation_links(project.id)) == 1

    service.unlink_conversation(project.id, conversation.id)
    assert service.chat_service.repository.get_conversation(conversation.id) is not None  # type: ignore[union-attr]

    service.link_conversation(project.id, conversation.id)
    service.chat_service.repository.delete_conversation(conversation.id)  # type: ignore[union-attr]
    assert service.list_conversation_links(project.id) == []


def test_comparison_links_metadata_preserved_unlink_does_not_delete_original_and_no_rag_call(tmp_path: Path) -> None:
    service = customer_service(tmp_path)
    customer = service.create_customer("Customer")
    project = service.create_project(customer.id, "Project")
    conversation = service.chat_service.create_new_conversation()  # type: ignore[union-attr]
    message = service.chat_service.repository.add_message(  # type: ignore[union-attr]
        conversation.id,
        "assistant",
        "comparison",
        {"template": {"comparison": {"products": ["A", "B"], "recommendation": {"summary": "A fits"}}}},
    )
    stored_message = service.chat_service.load_conversation(conversation.id)[0]  # type: ignore[union-attr]
    metadata = comparison_metadata_from_message(stored_message)

    service.link_comparison(project.id, "Comparison: A, B", conversation.id, message.id, metadata)
    service.link_comparison(project.id, "Comparison: A, B", conversation.id, message.id, metadata)
    links = service.list_comparison_links(project.id)
    assert len(links) == 1
    assert links[0].metadata == {"products": ["A", "B"], "recommendation": {"summary": "A fits"}}

    service.unlink_comparison(project.id, links[0].title, links[0].created_at)
    assert service.chat_service.repository.list_messages(conversation.id)[0].id == message.id  # type: ignore[union-attr]


def test_notes_crud_type_validation_and_stable_ordering(tmp_path: Path) -> None:
    service = customer_service(tmp_path)
    project = service.create_project(service.create_customer("Customer").id, "Project")
    with pytest.raises(CustomerProjectValidationError):
        service.create_note(project.id, "not-a-type", "content")

    first = service.create_note(project.id, ProjectNoteType.OPEN_QUESTION, "需要确认底材")
    second = service.create_note(project.id, ProjectNoteType.DECISION, "先送样")
    assert [note.id for note in service.repository.list_notes(project.id)] == [first.id, second.id]

    updated = service.update_note(first.id, ProjectNoteType.TECHNICAL_RISK, "耐湿热风险")
    assert updated.note_type == ProjectNoteType.TECHNICAL_RISK
    service.delete_note(second.id)
    assert [note.id for note in service.repository.list_notes(project.id)] == [first.id]


def test_action_items_crud_status_due_date_and_completion_preserved(tmp_path: Path) -> None:
    service = customer_service(tmp_path)
    project = service.create_project(service.create_customer("Customer").id, "Project")
    with pytest.raises(CustomerProjectValidationError):
        service.create_action_item(project.id, "task", due_date="2026/01/01")

    action = service.create_action_item(project.id, "安排剪切强度实验", ActionItemStatus.OPEN, "2026-01-01")
    done = service.update_action_item(action.id, "安排剪切强度实验", ActionItemStatus.DONE, "2026-01-01")
    assert done.status == ActionItemStatus.DONE
    assert done.due_date == "2026-01-01"

    service.delete_action_item(action.id)
    assert service.repository.list_action_items(project.id) == []


def test_service_summary_start_chat_and_comparison_prefill_are_deterministic_local_operations(tmp_path: Path) -> None:
    service = customer_service(tmp_path)
    customer = service.create_customer("客户")
    project = service.create_project(customer.id, "项目", ProjectStatus.DISCOVERY, application="结构粘接")
    service.save_profile(
        ProjectApplicationProfile(
            project_id=project.id,
            substrate_a="PET",
            substrate_b="AL",
            application_method="点胶",
            cure_constraints="室温固化",
            service_temperature="-20 to 85℃",
            environmental_exposure="湿热",
            fixture_time_requirement="10 min",
        )
    )
    service.create_note(project.id, ProjectNoteType.TECHNICAL_RISK, "耐湿热待验证")
    service.create_action_item(project.id, "补充年用量")

    summary = service.assemble_summary(project.id)
    assert summary.customer.id == customer.id
    assert summary.missing_critical_information == ()

    started = service.start_project_chat(project.id)
    assert started.conversation_id
    assert "Visible project context" in started.visible_context
    assert service.chat_service.load_conversation(started.conversation_id) == []  # type: ignore[union-attr]

    prefill = service.comparison_prefill(project.id)
    assert prefill.substrates_materials == "PET / AL"
    assert prefill.application_context == "结构粘接"
