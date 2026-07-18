from __future__ import annotations

from src.ingestion.pdf_parser import PDFPage, PageExtractionStatus
from src.structure.heading_detector import detect_headings


def page(text: str, number: int) -> PDFPage:
    return PDFPage("doc", "manual.pdf", "manual.pdf", number, text, len(text), PageExtractionStatus.SUCCESS, False)


def test_chapter_marker_parsing() -> None:
    result = detect_headings((page("第一章 客户关系\n正文内容", 1),))

    assert result.candidates[0].title == "第一章 客户关系"
    assert result.candidates[0].level == 1


def test_numbered_heading_parsing() -> None:
    result = detect_headings((page("1.1 沟通技巧\n正文内容", 2),))

    assert result.candidates[0].level == 2
    assert result.candidates[0].page_number == 2


def test_nested_heading_levels() -> None:
    result = detect_headings((page("1.1.1 Surface Energy\n正文内容", 3),))

    assert result.candidates[0].level == 3


def test_repeated_headers_are_not_detected_as_sections() -> None:
    pages = tuple(page("内部资料\n1.1 正文标题\n内容", number) for number in range(1, 6))

    result = detect_headings(pages)

    assert "内部资料" in result.repeated_lines
    assert all(candidate.title != "内部资料" for candidate in result.candidates)


def test_page_numbers_are_not_detected_as_headings() -> None:
    result = detect_headings((page("12\n1. 正常标题\n内容", 1),))

    assert all(candidate.title != "12" for candidate in result.candidates)
    assert any(candidate.title == "1. 正常标题" for candidate in result.candidates)


def test_promotional_numbered_list_items_are_not_headings() -> None:
    result = detect_headings(
        (
            page(
                "1、扫码了解：\n"
                "2、公众号延展学习：\n"
                "3、广智本人微信（获取此文件赠好友位一个）\n"
                "正文说明",
                5,
            ),
        )
    )

    assert result.candidates == ()


def test_generic_numbered_lists_are_suppressed() -> None:
    result = detect_headings(
        (
            page(
                "1、行业上下游交换项目（很多）\n"
                "2、客户转介绍\n"
                "3、朋友介绍\n"
                "正文内容",
                6,
            ),
        )
    )

    assert result.candidates == ()


def test_front_matter_is_detected_as_level_one() -> None:
    result = detect_headings((page("广智寄语\n正文内容", 1),))

    assert result.candidates[0].title == "广智寄语"
    assert result.candidates[0].level == 1
    assert result.candidates[0].confidence >= 0.8
