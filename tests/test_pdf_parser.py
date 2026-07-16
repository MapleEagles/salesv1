from __future__ import annotations

from pathlib import Path

import fitz

from src.ingestion.pdf_parser import PDFParseStatus, PDFParser, PageExtractionStatus


def create_pdf(path: Path, pages: list[str]) -> None:
    document = fitz.open()
    for text in pages:
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text, fontsize=12, fontname="china-s")
    document.save(path)
    document.close()


def test_single_page_pdf(tmp_path: Path) -> None:
    pdf_path = tmp_path / "single.pdf"
    create_pdf(pdf_path, ["ASTM D1002 3.5 MPa"])

    parsed = PDFParser(tmp_path).parse_pdf(pdf_path)

    assert parsed.summary.page_count == 1
    assert parsed.summary.parsed_pages == 1
    assert parsed.pages[0].page_number == 1
    assert "ASTM D1002" in parsed.pages[0].extracted_text


def test_multi_page_pdf(tmp_path: Path) -> None:
    pdf_path = tmp_path / "multi.pdf"
    create_pdf(pdf_path, ["First page content", "Second page content"])

    parsed = PDFParser(tmp_path).parse_pdf(pdf_path)

    assert parsed.summary.page_count == 2
    assert [page.page_number for page in parsed.pages] == [1, 2]


def test_chinese_text(tmp_path: Path) -> None:
    pdf_path = tmp_path / "中文内容.pdf"
    create_pdf(pdf_path, ["胶粘剂 剥离强度 85℃ 20%"])

    parsed = PDFParser(tmp_path).parse_pdf(pdf_path)

    assert "胶粘剂" in parsed.pages[0].extracted_text
    assert "85℃" in parsed.pages[0].extracted_text
    assert "20%" in parsed.pages[0].extracted_text


def test_blank_page(tmp_path: Path) -> None:
    pdf_path = tmp_path / "blank.pdf"
    create_pdf(pdf_path, [""])

    parsed = PDFParser(tmp_path).parse_pdf(pdf_path)

    assert parsed.summary.parse_status == PDFParseStatus.EMPTY
    assert parsed.pages[0].extraction_status == PageExtractionStatus.EMPTY
    assert parsed.pages[0].possible_scanned_page is True


def test_mixed_blank_and_text_pages(tmp_path: Path) -> None:
    pdf_path = tmp_path / "mixed.pdf"
    create_pdf(pdf_path, ["Adhesive lap shear strength", ""])

    parsed = PDFParser(tmp_path).parse_pdf(pdf_path)

    assert parsed.summary.page_count == 2
    assert parsed.summary.parsed_pages == 1
    assert parsed.summary.scanned_pages == 1
    assert parsed.summary.parse_status == PDFParseStatus.PARTIAL


def test_corrupted_pdf(tmp_path: Path) -> None:
    pdf_path = tmp_path / "corrupted.pdf"
    pdf_path.write_bytes(b"this is not a valid pdf")

    parsed = PDFParser(tmp_path).parse_pdf(pdf_path)

    assert parsed.summary.parse_status == PDFParseStatus.FAILED
    assert parsed.summary.failed_pages == 1
    assert parsed.pages[0].error_message


def test_chinese_filename(tmp_path: Path) -> None:
    pdf_path = tmp_path / "胶粘剂 技术资料.pdf"
    create_pdf(pdf_path, ["PET/AL A:B = 100:8"])

    pdf_files = PDFParser(tmp_path).discover_pdfs()

    assert len(pdf_files) == 1
    assert pdf_files[0].file_name == "胶粘剂 技术资料.pdf"


def test_recursive_folder_scanning(tmp_path: Path) -> None:
    nested_dir = tmp_path / "供应商 A" / "技术 资料"
    nested_dir.mkdir(parents=True)
    root_pdf = tmp_path / "root.pdf"
    nested_pdf = nested_dir / "nested.pdf"
    create_pdf(root_pdf, ["Root PDF"])
    create_pdf(nested_pdf, ["Nested PDF"])

    pdf_files = PDFParser(tmp_path).discover_pdfs()

    assert [pdf.relative_path for pdf in pdf_files] == ["root.pdf", "供应商 A/技术 资料/nested.pdf"]


def test_ignore_non_pdf(tmp_path: Path) -> None:
    create_pdf(tmp_path / "document.pdf", ["PDF"])
    (tmp_path / "notes.txt").write_text("not a PDF", encoding="utf-8")
    (tmp_path / "fake.pdf.txt").write_text("not a PDF", encoding="utf-8")

    pdf_files = PDFParser(tmp_path).discover_pdfs()

    assert len(pdf_files) == 1
    assert pdf_files[0].file_name == "document.pdf"


def test_page_numbering_starts_at_one(tmp_path: Path) -> None:
    pdf_path = tmp_path / "numbering.pdf"
    create_pdf(pdf_path, ["One", "Two", "Three"])

    parsed = PDFParser(tmp_path).parse_pdf(pdf_path)

    assert parsed.pages[0].page_number == 1
    assert parsed.pages[-1].page_number == 3


def test_corrupted_pdf_does_not_stop_other_pdfs(tmp_path: Path) -> None:
    create_pdf(tmp_path / "valid.pdf", ["Valid PDF with enough local text for successful parsing."])
    (tmp_path / "broken.pdf").write_bytes(b"broken")

    parsed_documents = PDFParser(tmp_path).parse_all()

    statuses = {document.summary.file_name: document.summary.parse_status for document in parsed_documents}
    assert statuses["valid.pdf"] == PDFParseStatus.SUCCESS
    assert statuses["broken.pdf"] == PDFParseStatus.FAILED


def test_document_status_logic(tmp_path: Path) -> None:
    success_pdf = tmp_path / "success.pdf"
    empty_pdf = tmp_path / "empty.pdf"
    partial_pdf = tmp_path / "partial.pdf"
    failed_pdf = tmp_path / "failed.pdf"
    create_pdf(success_pdf, ["This page has enough adhesive text for success."])
    create_pdf(empty_pdf, [""])
    create_pdf(partial_pdf, ["This page has enough adhesive text for partial.", ""])
    failed_pdf.write_bytes(b"broken")

    parser = PDFParser(tmp_path)

    assert parser.parse_pdf(success_pdf).summary.parse_status == PDFParseStatus.SUCCESS
    assert parser.parse_pdf(empty_pdf).summary.parse_status == PDFParseStatus.EMPTY
    assert parser.parse_pdf(partial_pdf).summary.parse_status == PDFParseStatus.PARTIAL
    assert parser.parse_pdf(failed_pdf).summary.parse_status == PDFParseStatus.FAILED
