from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import fitz


class PageExtractionStatus(str, Enum):
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    EMPTY = "EMPTY"


class PDFParseStatus(str, Enum):
    SUCCESS = "SUCCESS"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"
    EMPTY = "EMPTY"


@dataclass(frozen=True)
class PDFPage:
    document_id: str
    file_name: str
    relative_path: str
    page_number: int
    extracted_text: str
    character_count: int
    extraction_status: PageExtractionStatus
    possible_scanned_page: bool
    error_message: str | None = None


@dataclass(frozen=True)
class PDFDocumentSummary:
    document_id: str
    file_name: str
    page_count: int
    parsed_pages: int
    failed_pages: int
    scanned_pages: int
    total_characters: int
    parse_status: PDFParseStatus


@dataclass(frozen=True)
class ParsedPDFDocument:
    summary: PDFDocumentSummary
    pages: tuple[PDFPage, ...]


@dataclass(frozen=True)
class PDFFileInfo:
    path: Path
    file_name: str
    relative_path: str
    file_size_bytes: int
    document_id: str


class PDFParser:
    def __init__(self, documents_dir: Path, scanned_page_character_threshold: int = 20) -> None:
        self.documents_dir = documents_dir
        self.scanned_page_character_threshold = scanned_page_character_threshold

    def discover_pdfs(self) -> list[PDFFileInfo]:
        if not self.documents_dir.exists():
            return []
        if not self.documents_dir.is_dir():
            raise NotADirectoryError(f"PDF documents path is not a directory: {self.documents_dir}")

        pdf_paths = [
            path
            for path in self.documents_dir.rglob("*")
            if path.is_file() and path.suffix.casefold() == ".pdf"
        ]

        return [
            self._build_file_info(path)
            for path in sorted(pdf_paths, key=lambda item: self._relative_path_text(item).casefold())
        ]

    def parse_all(self) -> list[ParsedPDFDocument]:
        return [self.parse_pdf(pdf_info.path) for pdf_info in self.discover_pdfs()]

    def parse_pdf(self, pdf_path: Path) -> ParsedPDFDocument:
        pdf_info = self._build_file_info(pdf_path)

        try:
            with fitz.open(pdf_path) as document:
                pages = tuple(self._parse_page(document, index, pdf_info) for index in range(document.page_count))
        except (fitz.FileDataError, FileNotFoundError, PermissionError, RuntimeError, OSError, ValueError) as exc:
            return self._failed_document(pdf_info, str(exc))

        summary = self._summarize(pdf_info, pages)
        return ParsedPDFDocument(summary=summary, pages=pages)

    def _parse_page(self, document: fitz.Document, page_index: int, pdf_info: PDFFileInfo) -> PDFPage:
        page_number = page_index + 1

        try:
            page = document.load_page(page_index)
            extracted_text = normalize_whitespace(page.get_text("text"))
        except (RuntimeError, ValueError, OSError) as exc:
            return PDFPage(
                document_id=pdf_info.document_id,
                file_name=pdf_info.file_name,
                relative_path=pdf_info.relative_path,
                page_number=page_number,
                extracted_text="",
                character_count=0,
                extraction_status=PageExtractionStatus.FAILED,
                possible_scanned_page=False,
                error_message=str(exc),
            )

        character_count = len(extracted_text)
        possible_scanned_page = character_count < self.scanned_page_character_threshold
        extraction_status = PageExtractionStatus.SUCCESS if character_count > 0 else PageExtractionStatus.EMPTY

        return PDFPage(
            document_id=pdf_info.document_id,
            file_name=pdf_info.file_name,
            relative_path=pdf_info.relative_path,
            page_number=page_number,
            extracted_text=extracted_text,
            character_count=character_count,
            extraction_status=extraction_status,
            possible_scanned_page=possible_scanned_page,
            error_message=None,
        )

    def _summarize(self, pdf_info: PDFFileInfo, pages: tuple[PDFPage, ...]) -> PDFDocumentSummary:
        page_count = len(pages)
        failed_pages = sum(1 for page in pages if page.extraction_status == PageExtractionStatus.FAILED)
        parsed_pages = sum(1 for page in pages if page.extraction_status == PageExtractionStatus.SUCCESS)
        scanned_pages = sum(1 for page in pages if page.possible_scanned_page)
        total_characters = sum(page.character_count for page in pages)

        if page_count == 0:
            parse_status = PDFParseStatus.EMPTY
        elif failed_pages == page_count:
            parse_status = PDFParseStatus.FAILED
        elif parsed_pages == 0 and failed_pages == 0:
            parse_status = PDFParseStatus.EMPTY
        elif failed_pages > 0:
            parse_status = PDFParseStatus.PARTIAL
        elif scanned_pages > 0:
            parse_status = PDFParseStatus.PARTIAL
        else:
            parse_status = PDFParseStatus.SUCCESS

        return PDFDocumentSummary(
            document_id=pdf_info.document_id,
            file_name=pdf_info.file_name,
            page_count=page_count,
            parsed_pages=parsed_pages,
            failed_pages=failed_pages,
            scanned_pages=scanned_pages,
            total_characters=total_characters,
            parse_status=parse_status,
        )

    def _failed_document(self, pdf_info: PDFFileInfo, error_message: str) -> ParsedPDFDocument:
        page = PDFPage(
            document_id=pdf_info.document_id,
            file_name=pdf_info.file_name,
            relative_path=pdf_info.relative_path,
            page_number=1,
            extracted_text="",
            character_count=0,
            extraction_status=PageExtractionStatus.FAILED,
            possible_scanned_page=False,
            error_message=error_message,
        )
        summary = self._summarize(pdf_info, (page,))
        return ParsedPDFDocument(summary=summary, pages=(page,))

    def _build_file_info(self, pdf_path: Path) -> PDFFileInfo:
        relative_path = self._relative_path_text(pdf_path)
        return PDFFileInfo(
            path=pdf_path,
            file_name=pdf_path.name,
            relative_path=relative_path,
            file_size_bytes=pdf_path.stat().st_size if pdf_path.exists() else 0,
            document_id=build_document_id(relative_path),
        )

    def _relative_path_text(self, pdf_path: Path) -> str:
        try:
            relative_path = pdf_path.relative_to(self.documents_dir)
        except ValueError:
            relative_path = pdf_path.name
        return Path(relative_path).as_posix()


def build_document_id(relative_path: str) -> str:
    normalized_path = relative_path.replace("\\", "/")
    return hashlib.sha256(normalized_path.encode("utf-8")).hexdigest()[:16]


def normalize_whitespace(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[ \t\f\v]+", " ", normalized)
    normalized = "\n".join(line.strip() for line in normalized.split("\n"))
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()
