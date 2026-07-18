from __future__ import annotations

from src.chunking.preprocessor import detect_repeated_lines, preprocess_page_text
from src.ingestion.pdf_parser import PDFPage, PageExtractionStatus


def page(text: str, number: int) -> PDFPage:
    return PDFPage("doc", "manual.pdf", "manual.pdf", number, text, len(text), PageExtractionStatus.SUCCESS, False)


def test_repeated_headers_suppressed_for_chunk_construction() -> None:
    pages = tuple(page(f"内部资料\n正文内容{number}\n{number}", number) for number in range(1, 6))

    repeated = detect_repeated_lines(pages)
    cleaned = preprocess_page_text(pages[0].extracted_text, repeated)

    assert "内部资料" not in cleaned
    assert "正文内容1" in cleaned


def test_technical_text_is_preserved() -> None:
    text = "85℃ 20% 3.5 MPa ASTM D1002 PET/AL A:B = 100:8 NCO/OH = 1.05"

    cleaned = preprocess_page_text(text, set())

    assert cleaned == text
