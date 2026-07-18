from __future__ import annotations

from src.ingestion.pdf_parser import PDFPage, PageExtractionStatus
from src.structure.models import SectionSourceType
from src.structure.toc_detector import detect_toc_entries


def page(text: str, number: int = 1) -> PDFPage:
    return PDFPage("doc", "manual.pdf", "manual.pdf", number, text, len(text), PageExtractionStatus.SUCCESS, False)


def test_chinese_toc_detection() -> None:
    result = detect_toc_entries(
        (
            page("目录\n手册 1、沟通聊天........3\n1.1 沟通技巧........8\n第二章 客户关系........20"),
        )
    )

    assert result.detected_toc_pages == (1,)
    assert [candidate.title for candidate in result.candidates][:2] == ["手册 1、沟通聊天", "1.1 沟通技巧"]
    assert result.candidates[0].source_type == SectionSourceType.TOC


def test_english_toc_detection() -> None:
    result = detect_toc_entries((page("Table of Contents\nChapter 1 Introduction 5\nChapter 2 Products 12"),))

    assert result.detected_toc_pages == (1,)
    assert len(result.candidates) == 2
    assert result.candidates[0].referenced_page == 5


def test_dotted_leader_parsing() -> None:
    result = detect_toc_entries((page("Contents\nAdhesive Selection…… 15\nSurface Treatment........18"),))

    assert [candidate.page_number for candidate in result.candidates] == [15, 18]
    assert result.candidates[0].title == "Adhesive Selection"


def test_ambiguous_toc_lines_are_warned() -> None:
    result = detect_toc_entries((page("目录\n可能标题........x\n清晰标题........9"),))

    assert result.detected_toc_pages == (1,)
    assert result.warnings
