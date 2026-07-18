from __future__ import annotations

from src.chunking.chunk_builder import ChunkBuilder
from src.chunking.models import ChunkQualityStatus, ChunkType, ChunkingConfig
from src.ingestion.pdf_parser import PDFDocumentSummary, PDFPage, PDFParseStatus, ParsedPDFDocument, PageExtractionStatus
from src.structure.models import DocumentSection, SectionSourceType


def page(text: str, number: int) -> PDFPage:
    return PDFPage("doc", "manual.pdf", "manual.pdf", number, text, len(text), PageExtractionStatus.SUCCESS, False)


def parsed(pages: tuple[PDFPage, ...]) -> ParsedPDFDocument:
    return ParsedPDFDocument(
        PDFDocumentSummary("doc", "manual.pdf", len(pages), len(pages), 0, 0, sum(page.character_count for page in pages), PDFParseStatus.SUCCESS),
        pages,
    )


def section(section_id: str, title: str, start: int, end: int, parent: str | None = None, level: int = 1) -> DocumentSection:
    return DocumentSection(section_id, "doc", parent, title, title, level, 0, start, end, SectionSourceType.TOC, 0.9)


def test_short_section_becomes_one_chunk() -> None:
    result = ChunkBuilder().build(parsed((page("标题\n\n这是一个短章节正文，包含 85℃ 和 ASTM D1002。", 1),)), [section("s1", "标题", 1, 1)])

    assert result.total_chunks == 1
    assert result.chunks[0].chunk_type == ChunkType.SECTION


def test_long_section_splits_by_paragraphs_and_preserves_order() -> None:
    text = "\n\n".join(f"第{i}段 " + "内容" * 120 for i in range(1, 8))
    result = ChunkBuilder(ChunkingConfig(target_character_count=500, soft_maximum_character_count=700, hard_maximum_character_count=1200)).build(
        parsed((page(text, 1),)),
        [section("s1", "长章节", 1, 1)],
    )

    assert result.total_chunks > 1
    assert result.chunks[0].content.find("第1段") < result.chunks[-1].content.find("第7段") or "第7段" in result.chunks[-1].content


def test_chunks_never_cross_section_boundaries() -> None:
    pages = parsed((page("第一节正文", 1), page("第二节正文", 2)))
    result = ChunkBuilder().build(pages, [section("s1", "第一节", 1, 1), section("s2", "第二节", 2, 2)])

    assert {chunk.section_id for chunk in result.chunks} == {"s1", "s2"}
    assert all(chunk.start_page == chunk.end_page for chunk in result.chunks)


def test_child_sections_own_text_and_parent_container_is_skipped() -> None:
    pages = parsed((page("父章节\n\n子章节A正文", 1), page("子章节B正文", 2)))
    sections = [section("p", "父章节", 1, 2), section("c1", "子章节A", 1, 1, "p", 2), section("c2", "子章节B", 2, 2, "p", 2)]

    result = ChunkBuilder().build(pages, sections)

    assert {chunk.section_id for chunk in result.chunks} == {"c1", "c2"}


def test_list_chunk_stays_intact() -> None:
    text = "清单\n\n1、表面处理\n2、施胶\n3、固化"
    result = ChunkBuilder().build(parsed((page(text, 1),)), [section("s1", "清单", 1, 1)])

    assert result.chunks[0].chunk_type in {ChunkType.SECTION, ChunkType.PARAGRAPH_GROUP}
    assert "1、表面处理" in result.chunks[0].content
    assert "3、固化" in result.chunks[0].content


def test_large_list_splits_between_items() -> None:
    items = "\n".join(f"{i}、" + "内容" * 120 for i in range(1, 20))
    result = ChunkBuilder(ChunkingConfig(hard_maximum_character_count=500, soft_maximum_character_count=450, target_character_count=300)).build(
        parsed((page(items, 1),)),
        [section("s1", "大清单", 1, 1)],
    )

    assert result.total_chunks > 1
    assert all(chunk.chunk_type == ChunkType.LIST for chunk in result.chunks)


def test_table_like_block_stays_intact() -> None:
    text = "性能  数值  单位\n剪切强度  3.5  MPa\n温度  85  ℃"
    result = ChunkBuilder().build(parsed((page(text, 1),)), [section("s1", "表格", 1, 1)])

    assert result.chunks[0].chunk_type == ChunkType.SECTION
    assert "剪切强度" in result.chunks[0].content


def test_large_table_splits_between_rows() -> None:
    rows = "\n".join(f"项目{i}  {i}  MPa" + " 数据" * 80 for i in range(1, 20))
    result = ChunkBuilder(ChunkingConfig(hard_maximum_character_count=500, soft_maximum_character_count=450, target_character_count=300)).build(
        parsed((page(rows, 1),)),
        [section("s1", "大表格", 1, 1)],
    )

    assert result.total_chunks > 1
    assert all(chunk.chunk_type == ChunkType.TABLE_LIKE for chunk in result.chunks)


def test_oversized_paragraph_uses_fallback_and_flag() -> None:
    long_text = "这是很长的一句。" * 400
    result = ChunkBuilder(ChunkingConfig(hard_maximum_character_count=500, soft_maximum_character_count=450)).build(
        parsed((page(long_text, 1),)),
        [section("s1", "超长段落", 1, 1)],
    )

    assert any(chunk.chunk_type == ChunkType.FALLBACK for chunk in result.chunks)
    assert any("forced_split" in chunk.quality_flags for chunk in result.chunks)


def test_duplicate_chunk_content_detection() -> None:
    result = ChunkBuilder().build(parsed((page("重复正文", 1), page("重复正文", 2))), [section("s1", "A", 1, 1), section("s2", "B", 2, 2)])

    assert any(chunk.quality_status == ChunkQualityStatus.WARNING and "duplicate_content" in chunk.quality_flags for chunk in result.chunks)
