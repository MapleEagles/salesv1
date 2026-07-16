from __future__ import annotations

import streamlit as st

from src.config import get_settings, initialize_data_directories
from src.ingestion.pdf_parser import PDFParser, ParsedPDFDocument


def count_local_pdfs() -> int:
    settings = get_settings()
    return len(PDFParser(settings.documents_dir).discover_pdfs())


def format_file_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


def render_pdf_document_inspector(parser: PDFParser) -> None:
    st.header("PDF Document Inspector")

    pdf_files = parser.discover_pdfs()
    st.write(f"Number of PDFs: {len(pdf_files)}")

    if pdf_files:
        st.dataframe(
            [
                {
                    "File name": file_info.file_name,
                    "Relative path": file_info.relative_path,
                    "File size": format_file_size(file_info.file_size_bytes),
                }
                for file_info in pdf_files
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No local PDF files found in data/documents.")

    if st.button("Parse Local PDFs", disabled=not pdf_files):
        st.session_state["parsed_pdf_documents"] = parser.parse_all()

    parsed_documents = st.session_state.get("parsed_pdf_documents", [])
    if parsed_documents:
        render_parse_results(parsed_documents)


def render_parse_results(parsed_documents: list[ParsedPDFDocument]) -> None:
    st.subheader("Parsing Results")
    st.dataframe(
        [
            {
                "Filename": document.summary.file_name,
                "Page count": document.summary.page_count,
                "Characters": document.summary.total_characters,
                "Failed pages": document.summary.failed_pages,
                "Possible scanned pages": document.summary.scanned_pages,
                "Status": document.summary.parse_status.value,
            }
            for document in parsed_documents
        ],
        use_container_width=True,
        hide_index=True,
    )

    document_options = {
        f"{document.summary.file_name} ({document.pages[0].relative_path if document.pages else document.summary.document_id})": document
        for document in parsed_documents
    }
    selected_label = st.selectbox("Select a PDF", list(document_options.keys()))
    selected_document = document_options[selected_label]

    st.subheader("Page Text Preview")
    for page in selected_document.pages:
        with st.expander(f"{page.file_name} - Page {page.page_number}"):
            st.write(f"Filename: {page.file_name}")
            st.write(f"Page number: {page.page_number}")
            st.write(f"Characters: {page.character_count}")
            st.write(f"Status: {page.extraction_status.value}")
            if page.error_message:
                st.error(page.error_message)
            preview_text = page.extracted_text[:5000]
            if len(page.extracted_text) > len(preview_text):
                preview_text = f"{preview_text}\n\n[Preview truncated]"
            st.text_area("Extracted text", preview_text, height=220, disabled=True, key=f"{page.document_id}-{page.page_number}")


def main() -> None:
    settings = get_settings()
    directory_status = initialize_data_directories(settings)
    parser = PDFParser(settings.documents_dir)

    st.title("胶粘剂工程师智能体")
    st.subheader("当前阶段：本地 PDF 发现与解析")

    st.write("本地数据目录状态")
    st.table(
        [
            {"目录": name, "路径": str(path.relative_to(settings.project_root)), "状态": "可用" if directory_status[name] else "不可用"}
            for name, path in settings.required_data_directories().items()
        ]
    )

    st.write(f"OpenAI API 状态：{'已配置' if settings.openai_api_configured else '未配置'}")
    st.write(f"data/documents 中 PDF 文件数量：{count_local_pdfs()}")

    st.write("当前功能说明")
    st.write("本阶段仅支持本地 PDF 文件发现、基础文字解析、页码保留和页面预览。")
    st.warning("OCR、文档切分、知识检索、向量索引、OpenAI 调用、聊天和配方优化尚未实现。")

    render_pdf_document_inspector(parser)


if __name__ == "__main__":
    main()
