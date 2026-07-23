from __future__ import annotations

import csv
from io import BytesIO, StringIO
from pathlib import Path

import fitz
from docx import Document

from src.chat.models import ChatAnswerDisplay, ChatSourceSummary
from src.chat.repository import ChatRepository
from src.chat.service import ChatService
from src.comparison.models import ComparisonEvidenceStatus
from src.customers.export import CustomerProjectExportFormat, CustomerProjectExportOptions, CustomerProjectExportService
from src.customers.export.csv_exporter import export_action_items_csv
from src.customers.export.filenames import safe_project_report_filename
from src.customers.export.sanitization import sanitize_export_text
from src.customers.models import ActionItemStatus, ProjectApplicationProfile, ProjectNoteType, ProjectStatus
from src.customers.repository import CustomerRepository
from src.customers.service import CustomerProjectService


def make_services(tmp_path: Path) -> tuple[CustomerProjectService, ChatService, CustomerProjectExportService, str]:
    database_path = tmp_path / "database" / "test.db"
    chat_service = ChatService(ChatRepository(database_path))
    project_service = CustomerProjectService(CustomerRepository(database_path), chat_service)
    customer = project_service.create_customer(
        "上海客户",
        company_name="上海材料有限公司",
        contact_name="张工",
        email="zhang@example.com",
        phone="13800138000",
        notes=r"Stored from C:\Users\alice\secret.txt",
    )
    project = project_service.create_project(customer.id, "PET/AL 复合项目", ProjectStatus.TECHNICAL_REVIEW, application="PET/AL laminate")
    project_service.save_profile(
        ProjectApplicationProfile(
            project_id=project.id,
            substrate_a="PET",
            substrate_b="AL",
            application_method="辊涂",
            cure_constraints="室温固化 A:B = 100:8",
            service_temperature="-20 to 85℃",
            environmental_exposure="20% RH",
            production_constraints="3.5 MPa fixture pressure",
        )
    )
    project_service.create_note(project.id, ProjectNoteType.TECHNICAL_RISK, "耐湿热风险")
    project_service.create_note(project.id, ProjectNoteType.OPEN_QUESTION, "客户产线速度?")
    project_service.create_note(project.id, ProjectNoteType.CUSTOMER_REQUIREMENT, "ASTM D1002")
    project_service.create_note(project.id, ProjectNoteType.DECISION, "先送样")
    project_service.create_action_item(project.id, "安排剪切强度实验", ActionItemStatus.OPEN, "2000-01-01")
    project_service.create_action_item(project.id, "已完成老化实验", ActionItemStatus.DONE, "2000-01-01")

    conversation = chat_service.create_new_conversation()
    chat_service.rename_conversation(conversation.id, "Project chat")
    project_service.link_conversation(project.id, conversation.id)
    chat_service.append_user_message(conversation.id, "如何提高客户粘性?")
    answer = ChatAnswerDisplay(
        answer_text="Use stored evidence [E1].",
        cited_evidence_ids=("E1",),
        unsupported_citation_ids=(),
        insufficient_evidence=False,
        model="gpt-test",
        finish_reason="stop",
        sources=(
            ChatSourceSummary(
                evidence_id="E1",
                source_name="sales.pdf",
                document_id="doc1",
                section_id="sec1",
                chunk_id="chunk1",
                section_title="客户粘性",
                pages="375-376",
                category="sales",
                final_score=0.9,
                vector_score=0.8,
                title_score=0.1,
                excerpt="Customer stickiness evidence.",
            ),
        ),
        retrieval_result_count=1,
        included_evidence_count=1,
        context_character_count=100,
        template_metadata={"display_mode": "general"},
    )
    assistant = chat_service.append_assistant_message(conversation.id, "如何提高客户粘性?", answer)

    comparison_metadata = {
        "products": ["LD-101", "胶水B"],
        "selected_criteria": ["viscosity", "service_temperature"],
        "structured": True,
        "raw_answer": "Raw fallback [E1]",
        "criteria_results": [
            {
                "criterion_id": "viscosity",
                "criterion_name": "Viscosity",
                "product_values": [
                    {
                        "product_name": "LD-101",
                        "value": "1200 mPa.s",
                        "evidence_status": ComparisonEvidenceStatus.DIRECTLY_SUPPORTED.value,
                        "citation_references": ["[E1]"],
                        "evidence_excerpt": "1200 mPa.s evidence",
                    },
                    {
                        "product_name": "胶水B",
                        "value": "",
                        "evidence_status": ComparisonEvidenceStatus.NOT_FOUND.value,
                    },
                ],
            }
        ],
        "recommendation": {
            "summary": "LD-101 is better supported.",
            "limitations": "Confirm process window.",
            "missing_information": "Shelf life not found.",
            "evidence_status": ComparisonEvidenceStatus.DIRECTLY_SUPPORTED.value,
        },
    }
    project_service.link_comparison(
        project.id,
        "Comparison: LD-101, 胶水B",
        conversation.id,
        str(assistant.metadata.get("message_id")),
        comparison_metadata,
    )
    return project_service, chat_service, CustomerProjectExportService(project_service, chat_service), project.id


def test_export_model_conversion_privacy_unicode_field_order_and_missing_optional_fields(tmp_path: Path) -> None:
    _project_service, _chat_service, export_service, project_id = make_services(tmp_path)

    report = export_service.build_exportable(project_id)
    included = export_service.build_exportable(project_id, CustomerProjectExportOptions(include_contact_details=True))

    assert report.customer.email == ""
    assert report.customer.phone == ""
    assert included.customer.email == "zhang@example.com"
    assert included.customer.phone == "13800138000"
    assert report.application_profile is not None
    assert report.application_profile.service_temperature == "-20 to 85℃"
    assert "PET/AL" in report.project.title
    assert "ASTM D1002" in report.customer_requirements[0].content
    assert tuple(note.content for note in report.technical_risks) == ("耐湿热风险",)
    assert report.missing_information == ()


def test_action_items_status_overdue_and_csv_are_deterministic_utf8_bom(tmp_path: Path) -> None:
    _project_service, _chat_service, export_service, project_id = make_services(tmp_path)
    report = export_service.build_exportable(project_id)

    first = export_action_items_csv(report)
    second = export_action_items_csv(report)
    rows = list(csv.DictReader(StringIO(first.decode("utf-8-sig"))))

    assert first.startswith(b"\xef\xbb\xbf")
    assert first == second
    assert rows[0]["action_status"] == "Open"
    assert rows[0]["overdue"] == "Yes"
    assert rows[1]["action_status"] == "Done"
    assert rows[1]["overdue"] == "No"
    assert "object at" not in first.decode("utf-8-sig")


def test_conversation_summaries_and_transcripts_are_option_controlled_without_rag(tmp_path: Path) -> None:
    _project_service, _chat_service, export_service, project_id = make_services(tmp_path)

    default_report = export_service.build_exportable(project_id)
    transcript_report = export_service.build_exportable(project_id, CustomerProjectExportOptions(include_full_conversation_transcripts=True))

    conversation = default_report.linked_conversations[0]
    assert conversation.message_count == 2
    assert conversation.latest_user_preview == "如何提高客户粘性?"
    assert conversation.transcript == ()
    assert conversation.sources[0].source_title == "sales.pdf"
    assert [message.role for message in transcript_report.linked_conversations[0].transcript] == ["user", "assistant"]


def test_comparison_links_preserve_structured_rows_recommendation_sources_and_raw_fallback(tmp_path: Path) -> None:
    _project_service, _chat_service, export_service, project_id = make_services(tmp_path)

    comparison = export_service.build_exportable(project_id).linked_comparisons[0]

    assert comparison.products == ("LD-101", "胶水B")
    assert comparison.recommendation_summary == "LD-101 is better supported."
    assert comparison.recommendation_limitations == "Confirm process window."
    assert comparison.structured_rows[0].evidence_status == "Supported"
    assert comparison.structured_rows[1].evidence_status == "Not found"
    assert comparison.sources[0].citation_reference == "E1"
    assert comparison.raw_answer_fallback_available is True


def test_malformed_comparison_metadata_is_safe(tmp_path: Path) -> None:
    project_service, _chat_service, export_service, project_id = make_services(tmp_path)
    project_service.link_comparison(project_id, "Broken comparison", metadata={"criteria_results": "not-list"})

    report = export_service.build_exportable(project_id)

    broken = next(item for item in report.linked_comparisons if item.title == "Broken comparison")
    assert broken.structured_rows == ()
    assert broken.recommendation_summary == "Not available in saved data"


def test_deleted_conversation_reference_is_handled_safely(tmp_path: Path) -> None:
    project_service, _chat_service, export_service, project_id = make_services(tmp_path)
    with project_service.repository.database_path.open("rb"):
        pass
    from src.database import connect_database

    with connect_database(project_service.repository.database_path) as connection:
        connection.execute("PRAGMA foreign_keys = OFF")
        connection.execute(
            "INSERT OR IGNORE INTO project_conversations (project_id, conversation_id, created_at) VALUES (?, ?, ?)",
            (project_id, "missing-conversation", "2026-01-01T00:00:00+00:00"),
        )
        connection.commit()

    report = export_service.build_exportable(project_id)

    assert any(conversation.unavailable_notice for conversation in report.linked_conversations)


def test_docx_export_is_valid_and_contains_project_sections_without_contact_by_default(tmp_path: Path) -> None:
    _project_service, _chat_service, export_service, project_id = make_services(tmp_path)
    report = export_service.build_exportable(project_id)
    content = export_service.export(report, CustomerProjectExportFormat.DOCX).content
    document = Document(BytesIO(content))
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    table_text = "\n".join(cell.text for table in document.tables for row in table.rows for cell in row.cells)

    assert content.startswith(b"PK")
    assert "Customer Project Report" in text
    assert "Application Profile" in text
    assert "Linked Product Comparisons" in text
    assert "sales.pdf" in text
    assert "PET/AL 复合项目" in text + table_text
    assert "安排剪切强度实验" in table_text
    assert "zhang@example.com" not in text + table_text


def test_pdf_export_is_valid_and_contains_title_long_text_and_evidence_label(tmp_path: Path) -> None:
    project_service, _chat_service, export_service, project_id = make_services(tmp_path)
    project_service.create_note(project_id, ProjectNoteType.INTERNAL_NOTE, "长文本 " * 500)
    content = export_service.export(export_service.build_exportable(project_id), CustomerProjectExportFormat.PDF).content

    assert content.startswith(b"%PDF")
    with fitz.open(stream=content, filetype="pdf") as document:
        text = "\n".join(page.get_text() for page in document)
    assert "Customer Project Report" in text
    assert "LD-101" in text
    assert "E1" in text


def test_filename_rules_remove_invalid_characters_truncate_and_avoid_contact_leakage() -> None:
    filename = safe_project_report_filename("客户 <A> zhang@example.com", "Project: / Trial ? 13800138000 " * 20, "docx", "2026-07-22T12:34:56+00:00")

    assert filename.endswith(".docx")
    assert len(filename) <= 150
    assert not any(character in filename for character in '<>:"/\\|?*')
    assert "客户" in filename
    assert "example.com" not in filename
    assert "13800138000" not in filename


def test_security_sanitization_filters_sensitive_text_but_preserves_units() -> None:
    raw = "C:/Users/alice/file.pdf /data/chroma/index sk-testsecret123456789 Traceback (most recent call last): boom\nPET/AL 85℃ 20% 3.5 MPa A:B = 100:8"
    cleaned = sanitize_export_text(raw)

    assert "[local path removed]" in cleaned
    assert "[secret removed]" in cleaned
    assert "[traceback removed]" in cleaned
    assert "PET/AL" in cleaned
    assert "85℃" in cleaned
    assert "20%" in cleaned
    assert "3.5 MPa" in cleaned
    assert "A:B = 100:8" in cleaned
    assert "sk-testsecret" not in cleaned
