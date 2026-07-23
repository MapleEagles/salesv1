from __future__ import annotations

import csv
from io import BytesIO, StringIO
from pathlib import Path

import fitz
from docx import Document

from app import list_saved_comparison_messages
from src.chat.models import ChatAnswerDisplay, ChatSourceSummary
from src.chat.repository import ChatRepository
from src.chat.service import ChatService
from src.comparison.export import ComparisonExportService, ExportFormat
from src.comparison.export.models import ExportableComparison
from src.comparison.export.sanitization import sanitize_text
from src.comparison.models import (
    ComparisonContext,
    ComparisonEvidenceStatus,
    ComparisonProductValue,
    ComparisonRecommendation,
    ComparisonRequest,
    ComparisonResult,
    CriterionComparisonResult,
)


def test_comparison_result_converts_to_export_model_and_preserves_order() -> None:
    result = make_comparison_result()

    exportable = ComparisonExportService().from_result(result)

    assert exportable.products == ("LD-101", "胶水B")
    assert exportable.criteria == ("viscosity", "service_temperature")
    assert exportable.citations == ("E1",)
    assert exportable.source_summaries[0]["source_name"] == "TDS.pdf"
    assert "C:" not in exportable.raw_grounded_answer


def test_missing_structured_metadata_exports_raw_fallback() -> None:
    comparison = make_exportable(criteria_results=(), structured=False, parse_message="Table incomplete")
    csv_bytes = ComparisonExportService().export(comparison, ExportFormat.CSV).content
    rows = list(csv.DictReader(StringIO(csv_bytes.decode("utf-8-sig"))))

    assert rows[0]["criterion"] == "Structured table incomplete"
    assert "Available only in raw grounded answer" in rows[0]["value"]
    assert "Not found" in rows[0]["evidence_status"]


def test_sanitize_text_removes_absolute_paths_and_preserves_unicode() -> None:
    cleaned = sanitize_text(r"C:\Users\alice\secret.pdf 胶粘剂 85℃", 200)

    assert "[local path removed]" in cleaned
    assert "胶粘剂" in cleaned
    assert "85℃" in cleaned
    assert "C:" not in cleaned


def test_csv_export_is_deterministic_utf8_and_contains_evidence() -> None:
    comparison = make_exportable()
    first = ComparisonExportService().export(comparison, ExportFormat.CSV).content
    second = ComparisonExportService().export(comparison, ExportFormat.CSV).content
    rows = list(csv.DictReader(StringIO(first.decode("utf-8-sig"))))

    assert first.startswith(b"\xef\xbb\xbf")
    assert first == second
    assert rows[0]["criterion_id"] == "viscosity"
    assert rows[0]["product"] == "LD-101"
    assert rows[0]["evidence_status"] == "Supported"
    assert rows[0]["citation_references"] == "[E1]"
    assert rows[0]["source_title"] == "TDS.pdf"
    assert "object at" not in first.decode("utf-8-sig")
    assert "C:" not in first.decode("utf-8-sig")


def test_docx_export_is_valid_and_contains_sections() -> None:
    content = ComparisonExportService().export(make_exportable(), ExportFormat.DOCX).content
    document = Document(BytesIO(content))
    paragraphs = "\n".join(paragraph.text for paragraph in document.paragraphs)
    table_text = "\n".join(cell.text for table in document.tables for row in table.rows for cell in row.cells)

    assert content.startswith(b"PK")
    assert "Product Comparison" in paragraphs
    assert "Application Context" in paragraphs
    assert "Recommendation" in paragraphs
    assert "Sources" in paragraphs
    assert "LD-101" in table_text
    assert "胶水B" in table_text


def test_pdf_export_is_valid_and_handles_long_unicode_text() -> None:
    long_text = "胶粘剂证据 " * 250
    comparison = make_exportable(raw_grounded_answer=long_text)
    content = ComparisonExportService().export(comparison, ExportFormat.PDF).content

    assert content.startswith(b"%PDF")
    with fitz.open(stream=content, filetype="pdf") as document:
        text = "\n".join(page.get_text() for page in document)
    assert "Product Comparison" in text
    assert "LD-101" in text


def test_saved_comparison_metadata_can_be_exported_without_altering_chat(tmp_path: Path) -> None:
    chat_service = ChatService(ChatRepository(tmp_path / "chat.db"))
    conversation = chat_service.create_new_conversation()
    result = make_comparison_result()
    metadata = result.answer_display.template_metadata | {"comparison": result.metadata()}
    chat_service.append_user_message_with_metadata(conversation.id, "Compare products", metadata)
    chat_service.append_assistant_message(conversation.id, "Compare products", result.answer_display)
    before = chat_service.load_conversation(conversation.id)
    saved = list_saved_comparison_messages(chat_service)
    assert len(saved) == 1
    assistant_message = saved[0][1]

    exportable = ComparisonExportService().from_chat_message(assistant_message)
    exported = ComparisonExportService().export(exportable, ExportFormat.CSV)
    after = chat_service.load_conversation(conversation.id)

    assert exported.content
    assert exportable.products == ("LD-101", "胶水B")
    assert [message.content for message in before] == [message.content for message in after]


def make_comparison_result() -> ComparisonResult:
    return ComparisonResult(
        request=ComparisonRequest(
            products=("LD-101", "胶水B"),
            selected_criteria=("viscosity", "service_temperature"),
            context=ComparisonContext(application_context="PET/AL laminate"),
        ),
        criteria_results=make_criteria_results(),
        recommendation=ComparisonRecommendation(
            summary="LD-101 is better supported for the stated laminate [E1].",
            best_fit_product="LD-101",
            evidence_status=ComparisonEvidenceStatus.DIRECTLY_SUPPORTED,
            limitations="Confirm process window.",
            missing_information="Shelf life not found.",
        ),
        raw_answer=r"Raw grounded answer from C:\Users\alice\secret.pdf [E1]",
        answer_display=ChatAnswerDisplay(
            answer_text="Answer [E1]",
            cited_evidence_ids=("E1",),
            unsupported_citation_ids=(),
            insufficient_evidence=False,
            model="gpt-test",
            finish_reason="stop",
            sources=(
                ChatSourceSummary(
                    evidence_id="E1",
                    source_name="TDS.pdf",
                    document_id="doc1",
                    section_id="sec1",
                    chunk_id="chunk1",
                    section_title="性能数据",
                    pages="3-4",
                    category="primary",
                    final_score=0.9,
                    vector_score=0.8,
                    title_score=0.1,
                    excerpt="Viscosity is 1200 mPa.s for LD-101.",
                ),
            ),
            retrieval_result_count=1,
            included_evidence_count=1,
            context_character_count=100,
            template_metadata={"display_mode": "product_comparison_workspace"},
        ),
        structured=True,
    )


def make_exportable(
    criteria_results: tuple[CriterionComparisonResult, ...] | None = None,
    structured: bool = True,
    parse_message: str | None = None,
    raw_grounded_answer: str = "Grounded answer [E1]",
) -> ExportableComparison:
    return ExportableComparison(
        title="Product Comparison: LD-101 vs 胶水B",
        generated_at="2026-07-22T12:34:56+00:00",
        products=("LD-101", "胶水B"),
        criteria=("viscosity", "service_temperature"),
        context=ComparisonContext(application_context="PET/AL laminate"),
        criteria_results=make_criteria_results() if criteria_results is None else criteria_results,
        recommendation=ComparisonRecommendation(
            summary="LD-101 is better supported for the stated laminate [E1].",
            best_fit_product="LD-101",
            evidence_status=ComparisonEvidenceStatus.DIRECTLY_SUPPORTED,
            limitations="Confirm process window.",
            missing_information="Shelf life not found.",
        ),
        raw_grounded_answer=raw_grounded_answer,
        citations=("E1",),
        source_summaries=(
            {
                "evidence_id": "E1",
                "source_name": "TDS.pdf",
                "pages": "3-4",
                "section_title": "性能数据",
                "chunk_id": "chunk1",
                "excerpt": "Viscosity is 1200 mPa.s for LD-101.",
            },
        ),
        structured=structured,
        parse_message=parse_message,
        metadata={},
    )


def make_criteria_results() -> tuple[CriterionComparisonResult, ...]:
    return (
        CriterionComparisonResult(
            criterion_id="viscosity",
            criterion_name="Viscosity",
            product_values=(
                ComparisonProductValue(
                    product_name="LD-101",
                    value="1200 mPa.s",
                    evidence_status=ComparisonEvidenceStatus.DIRECTLY_SUPPORTED,
                    citation_references=("[E1]",),
                    evidence_excerpt="Viscosity is 1200 mPa.s.",
                ),
                ComparisonProductValue(
                    product_name="胶水B",
                    value="",
                    evidence_status=ComparisonEvidenceStatus.NOT_FOUND,
                    citation_references=(),
                ),
            ),
        ),
        CriterionComparisonResult(
            criterion_id="service_temperature",
            criterion_name="Service Temperature",
            product_values=(
                ComparisonProductValue(
                    product_name="LD-101",
                    value="85℃",
                    evidence_status=ComparisonEvidenceStatus.INFERRED,
                    citation_references=("[E1]",),
                    evidence_excerpt="Temperature evidence mentions 85℃.",
                    notes="Treat as inferred.",
                ),
                ComparisonProductValue(
                    product_name="胶水B",
                    value="Conflicting values",
                    evidence_status=ComparisonEvidenceStatus.CONFLICTING,
                    citation_references=("[E1]",),
                    evidence_excerpt="Conflicting source claims.",
                ),
            ),
        ),
    )
