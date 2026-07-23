from __future__ import annotations

from io import BytesIO
from pathlib import Path

from docx import Document

from src.chat.repository import ChatRepository
from src.chat.service import ChatService
from src.customers.communications import (
    CommunicationContextOptions,
    CommunicationDraftGenerationRequest,
    CommunicationDraftRepository,
    CommunicationDraftService,
    CommunicationDraftStatus,
    CommunicationGenerationMode,
    CommunicationLanguage,
    CommunicationRequestBuilder,
    CommunicationTone,
    draft_type_catalog,
    export_draft_docx,
    export_draft_txt,
)
from src.customers.communications.models import LANGUAGE_LABELS, TONE_LABELS
from src.customers.communications.service import draft_sources
from src.customers.models import ActionItemStatus, ProjectApplicationProfile, ProjectNoteType, ProjectStatus
from src.customers.repository import CustomerRepository
from src.customers.service import CustomerProjectService
from src.database import connect_database, initialize_database
from src.generation.models import GroundedAnswer, GroundedEvidence, PromptBuildResult
from src.rag.models import RAGDiagnostics, RAGResult
from src.retrieval.models import RetrievalDiagnostics, RetrievalQuery, RetrievalResult, RetrievalStatus, RetrievedChunk


class FakeRAGService:
    def __init__(self) -> None:
        self.calls: list[object] = []

    def run(self, request):
        self.calls.append(request)
        evidence = GroundedEvidence(
            evidence_id="E1",
            section_title="客户粘性",
            content="Evidence content",
            source_name="sales.pdf",
            document_id="doc1",
            section_id="sec1",
            chunk_id="chunk1",
            final_score=0.9,
        )
        chunk = RetrievedChunk(
            chunk_id="chunk1",
            document_id="doc1",
            document_title="sales.pdf",
            section_id="sec1",
            section_title="客户粘性",
            chunk_type="paragraph",
            text="Evidence content",
            rank=1,
            raw_distance=0.1,
            similarity_score=0.9,
            metadata={"file_name": "sales.pdf", "page_range": "375-376"},
            final_score=0.9,
        )
        return RAGResult(
            query=request.query,
            answer=GroundedAnswer(
                answer_text="Subject: Follow-up on PET/AL project\n\nEmail Body\nHello Zhang,\nThe available evidence supports a cautious next step [E1].",
                cited_evidence_ids=["E1"],
                available_evidence_ids=["E1"],
                unsupported_citation_ids=[],
                insufficient_evidence=False,
                model="gpt-test",
                finish_reason="stop",
            ),
            prompt=PromptBuildResult(
                system_prompt="system",
                user_prompt="user",
                included_evidence=(evidence,),
                excluded_evidence=(),
                context_character_count=100,
            ),
            retrieval_results=[
                RetrievalResult(
                    query=RetrievalQuery(text=request.query),
                    chunks=(chunk,),
                    diagnostics=RetrievalDiagnostics(status=RetrievalStatus.SUCCESS, message="ok", returned=1),
                )
            ],
            diagnostics=RAGDiagnostics(
                retrieval_result_count=1,
                included_evidence_count=1,
                excluded_evidence_count=0,
                context_character_count=100,
                cited_evidence_count=1,
                unsupported_citation_count=0,
                insufficient_evidence=False,
            ),
        )


def make_services(tmp_path: Path):
    database_path = tmp_path / "database" / "test.db"
    chat_service = ChatService(ChatRepository(database_path))
    project_service = CustomerProjectService(CustomerRepository(database_path), chat_service)
    customer = project_service.create_customer("上海客户", company_name="上海材料", email="secret@example.com", phone="13800138000")
    project = project_service.create_project(customer.id, "PET/AL 项目", ProjectStatus.TECHNICAL_REVIEW, application="PET/AL laminate")
    project_service.save_profile(
        ProjectApplicationProfile(
            project_id=project.id,
            substrate_a="PET",
            substrate_b="AL",
            application_method="辊涂",
            cure_constraints="A:B = 100:8",
            service_temperature="85℃",
            environmental_exposure="20%",
        )
    )
    project_service.create_note(project.id, ProjectNoteType.CUSTOMER_REQUIREMENT, "ASTM D1002")
    project_service.create_note(project.id, ProjectNoteType.TECHNICAL_RISK, "C:/Users/alice/risk.txt 耐湿热风险")
    project_service.create_note(project.id, ProjectNoteType.INTERNAL_NOTE, "Internal margin discussion")
    project_service.create_action_item(project.id, "Ask for production speed", ActionItemStatus.OPEN)
    conversation = chat_service.create_new_conversation()
    chat_service.rename_conversation(conversation.id, "Linked chat")
    project_service.link_conversation(project.id, conversation.id)
    chat_service.append_user_message(conversation.id, "Need follow-up")
    chat_service.append_assistant_message(conversation.id, "Need follow-up", FakeRAGService().run(type("Request", (), {"query": "q"})()).answer and _answer_display())
    project_service.link_comparison(
        project.id,
        "Comparison: A, B",
        metadata={"products": ["A", "B"], "recommendation": {"summary": "A is supported."}},
    )
    rag = FakeRAGService()
    builder = CommunicationRequestBuilder(project_service, chat_service)
    service = CommunicationDraftService(CommunicationDraftRepository(database_path), builder, rag)  # type: ignore[arg-type]
    return project_service, chat_service, service, rag, project.id


def _answer_display():
    from src.chat.models import ChatAnswerDisplay, ChatSourceSummary

    return ChatAnswerDisplay(
        answer_text="Stored answer [E1]",
        cited_evidence_ids=("E1",),
        unsupported_citation_ids=(),
        insufficient_evidence=False,
        model="gpt-test",
        finish_reason="stop",
        sources=(
            ChatSourceSummary("E1", "sales.pdf", "doc1", "sec1", "chunk1", "客户粘性", "375-376", "sales", 0.9, 0.8, 0.1, "excerpt"),
        ),
        retrieval_result_count=1,
        included_evidence_count=1,
        context_character_count=100,
    )


def test_draft_table_migration_idempotent_and_preserves_existing_data(tmp_path: Path) -> None:
    database_path = tmp_path / "database" / "test.db"
    initialize_database(database_path)
    with connect_database(database_path) as connection:
        connection.execute(
            """
            INSERT INTO customers (id, name, created_at, updated_at)
            VALUES ('customer-1', '客户', 't', 't')
            """
        )
        connection.commit()
    initialize_database(database_path)
    with connect_database(database_path) as connection:
        tables = {row["name"] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        row = connection.execute("SELECT name FROM customers WHERE id = 'customer-1'").fetchone()
    assert "customer_communication_drafts" in tables
    assert row["name"] == "客户"


def test_catalog_required_draft_types_unique_defaults_and_options() -> None:
    catalog = draft_type_catalog()
    ids = [item.id for item in catalog]
    assert len(catalog) == 10
    assert len(ids) == len(set(ids))
    assert "technical_response" in ids
    assert "general_customer_email" in ids
    assert all(item.default_tone in TONE_LABELS for item in catalog)
    assert CommunicationLanguage.ENGLISH in LANGUAGE_LABELS
    assert CommunicationLanguage.SIMPLIFIED_CHINESE in LANGUAGE_LABELS


def test_repository_create_get_list_update_delete_project_scope_unicode(tmp_path: Path) -> None:
    _project_service, _chat_service, service, _rag, project_id = make_services(tmp_path)
    manual = service.create_manual_draft(
        project_id=project_id,
        draft_type="general_customer_email",
        title="中文草稿",
        subject="主题",
        body="正文 85℃",
        language=CommunicationLanguage.SIMPLIFIED_CHINESE,
        tone=CommunicationTone.PROFESSIONAL,
    )
    assert service.get_draft(manual.id).subject == "主题"  # type: ignore[union-attr]
    assert service.list_drafts(project_id)[0].id == manual.id
    updated = service.update_draft(
        manual.id,
        title="中文草稿2",
        subject="主题2",
        body="正文2",
        language=CommunicationLanguage.SIMPLIFIED_CHINESE,
        tone=CommunicationTone.FORMAL,
        status=CommunicationDraftStatus.REVIEWED,
    )
    assert updated.status == CommunicationDraftStatus.REVIEWED
    service.delete_draft(manual.id)
    assert service.list_drafts(project_id) == []


def test_context_builder_selected_fields_exclusions_links_and_paths(tmp_path: Path) -> None:
    _project_service, _chat_service, service, _rag, project_id = make_services(tmp_path)
    summary = service.request_builder.project_service.assemble_summary(project_id)
    comparison_key = f"{summary.comparisons[0].title}|{summary.comparisons[0].created_at}"
    options = CommunicationContextOptions(
        include_company=False,
        include_technical_risks=False,
        include_internal_notes=False,
        selected_conversation_ids=(summary.conversations[0].conversation_id,),
        selected_comparison_keys=(comparison_key,),
        additional_user_notes="Please keep it concise.",
    )
    preview = service.preview_context(project_id, options)
    assert "上海客户" in preview.visible_context
    assert "上海材料" not in preview.visible_context
    assert "Internal margin" not in preview.visible_context
    assert "risk.txt" not in preview.visible_context
    assert "Linked chat" in preview.visible_context
    assert "A is supported" in preview.visible_context
    assert "Please keep it concise" in preview.visible_context


def test_request_builder_uses_customer_email_template_and_rag_request(tmp_path: Path) -> None:
    _project_service, _chat_service, service, _rag, project_id = make_services(tmp_path)
    rag_request, context = service.request_builder.build_rag_request(
        CommunicationDraftGenerationRequest(
            project_id=project_id,
            draft_type="technical_response",
            language=CommunicationLanguage.ENGLISH,
            tone=CommunicationTone.TECHNICAL,
            context_options=CommunicationContextOptions(),
        )
    )
    assert "Answer template: Customer Email Draft" in rag_request.query
    assert "Do not include unsupported technical claims" in rag_request.query
    assert "tone" not in rag_request.query.lower() or "grounding rules" in rag_request.query
    assert "PET/AL" in context.visible_context


def test_generation_explicit_one_rag_call_persists_sources_and_handles_edit_without_rerun(tmp_path: Path) -> None:
    _project_service, _chat_service, service, rag, project_id = make_services(tmp_path)
    draft = service.generate_draft(
        CommunicationDraftGenerationRequest(
            project_id=project_id,
            draft_type="technical_response",
            language=CommunicationLanguage.ENGLISH,
            tone=CommunicationTone.TECHNICAL,
            context_options=CommunicationContextOptions(),
        )
    )
    assert len(rag.calls) == 1
    assert draft.subject == "Follow-up on PET/AL project"
    assert draft.generation_mode == CommunicationGenerationMode.GENERATED
    assert draft_sources(draft)[0].source_title == "sales.pdf"

    edited = service.update_draft(
        draft.id,
        title=draft.title,
        subject=draft.subject,
        body=draft.body + "\nEdited.",
        language=draft.language,
        tone=draft.tone,
        status=draft.status,
    )
    assert len(rag.calls) == 1
    assert edited.generation_mode == CommunicationGenerationMode.EDITED_GENERATED
    assert edited.source_metadata == draft.source_metadata


def test_manual_duplicate_archive_and_exports(tmp_path: Path) -> None:
    project_service, _chat_service, service, rag, project_id = make_services(tmp_path)
    manual = service.create_manual_draft(
        project_id=project_id,
        draft_type="general_customer_email",
        title="Manual",
        subject="Manual subject",
        body="Manual body 胶粘剂",
        language=CommunicationLanguage.SIMPLIFIED_CHINESE,
        tone=CommunicationTone.PROFESSIONAL,
    )
    assert len(rag.calls) == 0
    copied = service.duplicate_draft(manual.id)
    archived = service.archive_draft(copied.id)
    assert archived.status == CommunicationDraftStatus.ARCHIVED
    summary = project_service.assemble_summary(project_id)
    txt = export_draft_txt(manual, summary.customer, summary.project)
    docx = export_draft_docx(manual, summary.customer, summary.project, include_evidence=True)
    document = Document(BytesIO(docx.content))
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    assert txt.content.startswith(b"\xef\xbb\xbf")
    assert "Manual body" in txt.content.decode("utf-8-sig")
    assert "Manual subject" in text
    assert "Evidence Appendix" in text
