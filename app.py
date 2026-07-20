from __future__ import annotations

import streamlit as st

from src.config import get_settings, initialize_data_directories
from src.database import get_database_path
from src.embedding.embedding_service import EmbeddingService
from src.ingestion.pdf_parser import ParsedPDFDocument
from src.services.document_service import (
    DocumentCategory,
    DocumentRecord,
    DocumentService,
    StoredParseStatus,
)
from src.services.chunk_service import ChunkService
from src.services.structure_service import StructureService
from src.structure.models import DocumentSection
from src.chunking.models import ChunkQualityStatus, ChunkType, KnowledgeChunk
from src.embedding.config import MISSING_OPENAI_API_KEY_MESSAGE, openai_api_diagnostics, resolve_openai_api_key
from src.embedding.models import EmbeddingStatus
from src.vector_index.chroma_store import ChromaVectorStore
from src.vector_index.config import get_vector_index_config
from src.vector_index.index_service import IndexService
from src.vector_index.models import EmbeddingProfile
from src.vector_index.validator import VectorIndexValidator


def format_file_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


def render_document_library(
    document_service: DocumentService,
    structure_service: StructureService,
    chunk_service: ChunkService,
    embedding_service: EmbeddingService,
) -> None:
    st.header("Document Library")

    if st.button("Synchronize Document Library"):
        summary = document_service.synchronize()
        st.session_state["sync_summary"] = summary
        st.session_state.pop("selected_parsed_document", None)

    sync_summary = st.session_state.get("sync_summary")
    if sync_summary:
        st.write(
            {
                "discovered": sync_summary.discovered,
                "added": sync_summary.added,
                "changed": sync_summary.changed,
                "unchanged": sync_summary.unchanged,
                "missing": sync_summary.missing,
                "errors": sync_summary.errors,
            }
        )

    category_filter, parse_status_filter, enabled_filter, keyword_filter = render_filters()
    documents = document_service.list_documents(
        category=category_filter,
        parse_status=parse_status_filter,
        enabled=enabled_filter,
        filename_keyword=keyword_filter,
    )

    render_document_table(documents)
    if not documents:
        st.info("No documents in the local library. Click Synchronize Document Library to scan data/documents.")
        return

    selected_document = select_document(documents)
    render_document_details(selected_document)
    render_document_editor(document_service, selected_document)
    render_parse_controls(document_service, selected_document)
    render_document_structure(document_service, structure_service, chunk_service, selected_document)
    render_embedding_engine(embedding_service)


def render_filters() -> tuple[DocumentCategory | None, str | None, bool | None, str | None]:
    st.subheader("Filters")
    category_labels = ["all"] + [category.value for category in DocumentCategory]
    parse_status_labels = ["all"] + [status.value for status in StoredParseStatus]
    enabled_labels = ["all", "enabled", "missing/disabled"]

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        selected_category = st.selectbox("Category", category_labels)
    with col2:
        selected_parse_status = st.selectbox("Parse status", parse_status_labels)
    with col3:
        selected_enabled = st.selectbox("Enabled status", enabled_labels)
    with col4:
        keyword = st.text_input("Filename keyword")

    category = None if selected_category == "all" else DocumentCategory(selected_category)
    parse_status = None if selected_parse_status == "all" else selected_parse_status
    enabled = None
    if selected_enabled == "enabled":
        enabled = True
    elif selected_enabled == "missing/disabled":
        enabled = False

    return category, parse_status, enabled, keyword.strip() or None


def render_document_table(documents: list[DocumentRecord]) -> None:
    st.subheader("Documents")
    st.dataframe(
        [
            {
                "file name": document.file_name,
                "category": document.category.value,
                "relative path": document.relative_path,
                "page count": document.page_count,
                "characters": document.total_character_count,
                "parse status": document.parse_status,
                "file size": format_file_size(document.file_size_bytes),
                "modified time": document.modified_at,
                "enabled": document.is_enabled,
            }
            for document in documents
        ],
        use_container_width=True,
        hide_index=True,
    )


def select_document(documents: list[DocumentRecord]) -> DocumentRecord:
    options = {f"{document.file_name} ({document.relative_path})": document for document in documents}
    selected_label = st.selectbox("Select document", list(options.keys()))
    return options[selected_label]


def render_document_details(document: DocumentRecord) -> None:
    st.subheader("Document Details")
    st.table(
        [
            {"field": "document id", "value": document.id},
            {"field": "file hash", "value": document.file_hash},
            {"field": "relative path", "value": document.relative_path},
            {"field": "category", "value": document.category.value},
            {"field": "size", "value": format_file_size(document.file_size_bytes)},
            {"field": "modified time", "value": document.modified_at},
            {"field": "page count", "value": document.page_count},
            {"field": "character count", "value": document.total_character_count},
            {"field": "parse status", "value": document.parse_status},
            {"field": "discovered time", "value": document.discovered_at},
            {"field": "last parsed time", "value": document.last_parsed_at},
            {"field": "notes", "value": document.notes or ""},
        ]
    )


def render_document_editor(document_service: DocumentService, document: DocumentRecord) -> None:
    st.subheader("Editable Metadata")
    with st.form(f"edit-{document.id}"):
        category_values = [category.value for category in DocumentCategory]
        selected_category = st.selectbox(
            "Category",
            category_values,
            index=category_values.index(document.category.value),
        )
        is_enabled = st.checkbox("Enabled", value=document.is_enabled)
        notes = st.text_area("Notes", value=document.notes or "", height=120)
        submitted = st.form_submit_button("Save Editable Metadata")

    if submitted:
        document_service.update_editable_fields(
            document_id=document.id,
            category=DocumentCategory(selected_category),
            is_enabled=is_enabled,
            notes=notes.strip() or None,
        )
        st.success("Editable metadata saved.")


def render_parse_controls(document_service: DocumentService, document: DocumentRecord) -> None:
    st.subheader("Parse Controls")
    col1, col2 = st.columns(2)
    parse_clicked = col1.button("Parse selected PDF", disabled=not document.is_enabled)
    reparse_clicked = col2.button("Reparse selected PDF", disabled=not document.is_enabled)

    if parse_clicked or reparse_clicked:
        parsed_document = document_service.parse_document(document)
        st.session_state["selected_parsed_document"] = parsed_document
        st.success(f"Parsed {document.file_name}: {parsed_document.summary.parse_status.value}")

    parsed_document = st.session_state.get("selected_parsed_document")
    if parsed_document and parsed_document.summary.document_id == document.id:
        render_page_preview(parsed_document)


def render_page_preview(parsed_document: ParsedPDFDocument) -> None:
    st.subheader("Page Preview")
    if not parsed_document.pages:
        st.info("No parsed pages available.")
        return

    page_number = st.number_input(
        "Page number",
        min_value=1,
        max_value=len(parsed_document.pages),
        value=1,
        step=1,
    )
    page = parsed_document.pages[int(page_number) - 1]

    st.write(f"Filename: {page.file_name}")
    st.write(f"Page number: {page.page_number}")
    st.write(f"Characters: {page.character_count}")
    st.write(f"Status: {page.extraction_status.value}")
    if page.error_message:
        st.error(page.error_message)

    preview_text = page.extracted_text[:5000]
    if len(page.extracted_text) > len(preview_text):
        preview_text = f"{preview_text}\n\n[Preview truncated]"
    st.text_area("Extracted text", preview_text, height=260, disabled=True, key=f"preview-{page.document_id}-{page.page_number}")


def render_document_structure(
    document_service: DocumentService,
    structure_service: StructureService,
    chunk_service: ChunkService,
    document: DocumentRecord,
) -> None:
    st.header("Document Structure")
    if document.page_count is None:
        st.info("Parse the selected PDF before detecting document structure.")
        return

    if st.button("Detect Document Structure", disabled=not document.is_enabled):
        parsed_document = document_service.parse_document(document)
        structure = structure_service.detect_structure(document, parsed_document, overwrite_manual=False)
        st.session_state["structure_detection_summary"] = {
            "document_id": document.id,
            "total_sections": len(structure.sections),
            "detected_toc_pages": ", ".join(str(page) for page in structure.detected_toc_pages) or "None",
            "warnings": structure.warnings,
            "status": structure.status.value,
            "diagnostics": structure.diagnostics,
        }
        st.session_state["selected_parsed_document"] = parsed_document
        st.success(f"Detected {len(structure.sections)} sections.")

    render_structure_summary(document.id, structure_service)
    sections = structure_service.list_sections(document.id)
    if not sections:
        st.info("No document sections stored yet.")
        render_add_section_form(structure_service, document, sections)
        return

    filtered_sections = render_structure_table(sections)
    if not filtered_sections:
        st.info("No sections match the current structure filters.")
        render_add_section_form(structure_service, document, sections)
        return
    selected_section = select_section(filtered_sections)
    render_section_preview(selected_section)
    render_section_editor(structure_service, document, selected_section, sections)
    render_add_section_form(structure_service, document, sections)
    render_knowledge_chunks(document_service, structure_service, chunk_service, document)


def render_structure_summary(document_id: str, structure_service: StructureService) -> None:
    sections = structure_service.list_sections(document_id)
    summary = st.session_state.get("structure_detection_summary")
    if summary and summary.get("document_id") == document_id:
        warnings = summary["warnings"]
        st.write(
            {
                "status": summary["status"],
                "total sections": summary["total_sections"],
                "accepted candidates": sum(1 for diagnostic in summary.get("diagnostics", ()) if diagnostic.accepted),
                "rejected candidates": sum(1 for diagnostic in summary.get("diagnostics", ()) if not diagnostic.accepted),
                "detected TOC pages": summary["detected_toc_pages"],
                "warnings": len(warnings),
            }
        )
        for warning in warnings[:10]:
            st.warning(warning)
        with st.expander("Candidate diagnostics", expanded=False):
            diagnostics = summary.get("diagnostics", ())
            st.dataframe(
                [
                    {
                        "title": diagnostic.title,
                        "page": diagnostic.page_number,
                        "level": diagnostic.proposed_level,
                        "source": diagnostic.source_type.value,
                        "confidence": diagnostic.confidence,
                        "accepted": diagnostic.accepted,
                        "reason": diagnostic.reason,
                    }
                    for diagnostic in diagnostics[:300]
                ],
                use_container_width=True,
                hide_index=True,
            )

    if sections:
        confidence_values = [section.confidence for section in sections if section.confidence is not None]
        st.write(
            {
                "stored sections": len(sections),
                "level 1": sum(1 for section in sections if section.level == 1),
                "level 2": sum(1 for section in sections if section.level == 2),
                "level 3": sum(1 for section in sections if section.level == 3),
                "average confidence": round(sum(confidence_values) / len(confidence_values), 2) if confidence_values else None,
            }
        )


def render_structure_table(sections: list[DocumentSection]) -> list[DocumentSection]:
    st.subheader("Structure Browser")
    level_filter = st.selectbox("Structure level filter", ["all", "1", "2", "3"])
    source_filter = st.selectbox("Structure source filter", ["all", "toc", "heading", "manual", "inferred"])
    hide_low_confidence = st.checkbox("Hide low-confidence sections", value=True)
    row_limit = st.number_input("Maximum rows", min_value=20, max_value=500, value=120, step=20)

    filtered_sections = sections
    if level_filter != "all":
        filtered_sections = [section for section in filtered_sections if section.level == int(level_filter)]
    if source_filter != "all":
        filtered_sections = [section for section in filtered_sections if section.source_type.value == source_filter]
    if hide_low_confidence:
        filtered_sections = [section for section in filtered_sections if section.is_manual or section.confidence is None or section.confidence >= 0.68]
    displayed_sections = filtered_sections[: int(row_limit)]

    st.dataframe(
        [
            {
                "title": f"{'[manual] ' if section.is_manual else ''}{'  ' * (section.level - 1)}{section.title}",
                "level": section.level,
                "start page": section.start_page,
                "end page": section.end_page,
                "source type": section.source_type.value,
                "confidence": section.confidence,
                "manual": section.is_manual,
            }
            for section in displayed_sections
        ],
        use_container_width=True,
        hide_index=True,
    )
    if len(filtered_sections) > len(displayed_sections):
        st.caption(f"Showing {len(displayed_sections)} of {len(filtered_sections)} matching sections.")
    return displayed_sections


def select_section(sections: list[DocumentSection]) -> DocumentSection:
    options = {
        f"{'  ' * (section.level - 1)}{section.title} ({section.start_page}-{section.end_page})": section
        for section in sections
    }
    selected_label = st.selectbox("Select section", list(options.keys()))
    return options[selected_label]


def render_section_preview(section: DocumentSection) -> None:
    st.subheader("Section Preview")
    parsed_document = st.session_state.get("selected_parsed_document")
    st.write(f"Section title: {section.title}")
    st.write(f"Page range: {section.start_page}-{section.end_page}")
    if not parsed_document or parsed_document.summary.document_id != section.document_id:
        st.info("Parse or detect this document in the current session to preview section page text.")
        return

    first_page = parsed_document.pages[section.start_page - 1]
    st.text_area("First page text preview", first_page.extracted_text[:2500], height=180, disabled=True, key=f"section-first-{section.id}")
    if section.end_page != section.start_page and section.end_page <= len(parsed_document.pages):
        last_page = parsed_document.pages[section.end_page - 1]
        st.text_area("Last page text preview", last_page.extracted_text[:2500], height=180, disabled=True, key=f"section-last-{section.id}")


def render_section_editor(
    structure_service: StructureService,
    document: DocumentRecord,
    section: DocumentSection,
    sections: list[DocumentSection],
) -> None:
    st.subheader("Edit Selected Section")
    parent_options = {"None": None}
    for candidate in sections:
        if candidate.id != section.id:
            parent_options[f"{candidate.title} ({candidate.start_page}-{candidate.end_page})"] = candidate.id

    with st.form(f"edit-section-{section.id}"):
        title = st.text_input("Section title", value=section.title)
        level = st.number_input("Level", min_value=1, max_value=3, value=section.level, step=1)
        start_page = st.number_input("Start page", min_value=1, max_value=max(document.page_count or section.end_page, 1), value=section.start_page, step=1)
        end_page = st.number_input("End page", min_value=1, max_value=max(document.page_count or section.end_page, 1), value=section.end_page, step=1)
        current_parent_label = next((label for label, value in parent_options.items() if value == section.parent_section_id), "None")
        parent_label = st.selectbox("Parent section", list(parent_options.keys()), index=list(parent_options.keys()).index(current_parent_label))
        save_clicked = st.form_submit_button("Save Section Edit")

    if save_clicked:
        try:
            structure_service.update_manual_section(
                section_id=section.id,
                title=title,
                level=int(level),
                start_page=int(start_page),
                end_page=int(end_page),
                parent_section_id=parent_options[parent_label],
            )
            st.success("Section saved as manual edit.")
        except ValueError as exc:
            st.error(str(exc))

    if st.button("Delete Selected Section"):
        structure_service.delete_section(section.id)
        st.success("Section deleted.")


def render_add_section_form(
    structure_service: StructureService,
    document: DocumentRecord,
    sections: list[DocumentSection],
) -> None:
    st.subheader("Add Manual Section")
    parent_options = {"None": None}
    for section in sections:
        parent_options[f"{section.title} ({section.start_page}-{section.end_page})"] = section.id

    with st.form(f"add-section-{document.id}"):
        title = st.text_input("New section title")
        level = st.number_input("New level", min_value=1, max_value=3, value=1, step=1)
        max_page = max(document.page_count or 1, 1)
        start_page = st.number_input("New start page", min_value=1, max_value=max_page, value=1, step=1)
        end_page = st.number_input("New end page", min_value=1, max_value=max_page, value=max_page, step=1)
        parent_label = st.selectbox("New parent section", list(parent_options.keys()))
        add_clicked = st.form_submit_button("Add Section")

    if add_clicked:
        try:
            structure_service.add_manual_section(
                document_id=document.id,
                title=title,
                level=int(level),
                start_page=int(start_page),
                end_page=int(end_page),
                parent_section_id=parent_options[parent_label],
            )
            st.success("Manual section added.")
        except ValueError as exc:
            st.error(str(exc))


def render_knowledge_chunks(
    document_service: DocumentService,
    structure_service: StructureService,
    chunk_service: ChunkService,
    document: DocumentRecord,
) -> None:
    st.header("Knowledge Chunks")
    sections = structure_service.list_sections(document.id)
    if not sections:
        st.info("Detect and persist document sections before building chunks.")
        return

    overwrite_manual = st.checkbox("Rebuild and replace manual chunks", value=False)
    if st.button("Build Knowledge Chunks", disabled=not document.is_enabled):
        parsed_document = document_service.parse_document(document)
        progress = st.progress(0)
        result = chunk_service.build_chunks_for_document(parsed_document, overwrite_manual=overwrite_manual)
        progress.progress(100)
        st.session_state["chunk_build_summary"] = result
        st.success(f"Built {result.total_chunks} chunks.")

    result = st.session_state.get("chunk_build_summary")
    if result and result.document_id == document.id:
        good = sum(1 for chunk in result.chunks if chunk.quality_status == ChunkQualityStatus.GOOD)
        warning = sum(1 for chunk in result.chunks if chunk.quality_status == ChunkQualityStatus.WARNING)
        avg_chars = round(sum(chunk.character_count for chunk in result.chunks) / len(result.chunks), 1) if result.chunks else 0
        avg_tokens = round(sum(chunk.token_estimate for chunk in result.chunks) / len(result.chunks), 1) if result.chunks else 0
        st.write(
            {
                "total sections": result.total_sections,
                "processed sections": result.processed_sections,
                "skipped sections": result.skipped_sections,
                "total chunks": result.total_chunks,
                "good chunks": good,
                "warning chunks": warning,
                "invalid chunks": result.invalid_chunks,
                "average characters": avg_chars,
                "average tokens": avg_tokens,
            }
        )
        with st.expander("Chunk build debug", expanded=False):
            st.dataframe(
                [
                    {
                        "section": item.section_title,
                        "pages": item.source_page_range,
                        "text length": item.extracted_text_length,
                        "paragraphs": item.paragraph_count,
                        "list blocks": item.list_block_count,
                        "table blocks": item.table_like_block_count,
                        "chunks": item.produced_chunk_count,
                        "skipped": item.skipped_reason,
                        "warnings": ", ".join(item.quality_warnings[:5]),
                    }
                    for item in result.debug[:300]
                ],
                use_container_width=True,
                hide_index=True,
            )

    section_filter, chunk_type_filter, quality_filter, keyword_filter = render_chunk_filters(sections)
    chunks = chunk_service.list_chunks(
        document.id,
        section_id=section_filter,
        chunk_type=chunk_type_filter,
        quality_status=quality_filter,
        keyword=keyword_filter,
    )
    if not chunks:
        st.info("No chunks match the current filters.")
        render_add_chunk_form(chunk_service, document, sections)
        return
    displayed_chunks = render_chunk_table(chunks, sections)
    selected_chunk = select_chunk(displayed_chunks)
    render_chunk_preview(selected_chunk, document, sections)
    render_chunk_editor(chunk_service, selected_chunk)
    render_add_chunk_form(chunk_service, document, sections)


def render_chunk_filters(sections: list[DocumentSection]) -> tuple[str | None, str | None, str | None, str | None]:
    section_options = {"all": None}
    for section in sections:
        section_options[f"{section.title} ({section.start_page}-{section.end_page})"] = section.id
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        section_label = st.selectbox("Chunk section", list(section_options.keys()))
    with col2:
        chunk_type = st.selectbox("Chunk type", ["all"] + [item.value for item in ChunkType])
    with col3:
        quality = st.selectbox("Chunk quality", ["all"] + [item.value for item in ChunkQualityStatus])
    with col4:
        keyword = st.text_input("Keyword in chunk")
    return (
        section_options[section_label],
        None if chunk_type == "all" else chunk_type,
        None if quality == "all" else quality,
        keyword.strip() or None,
    )


def render_chunk_table(chunks: list[KnowledgeChunk], sections: list[DocumentSection]) -> list[KnowledgeChunk]:
    section_titles = {section.id: section.title for section in sections}
    row_limit = st.number_input("Maximum chunk rows", min_value=20, max_value=500, value=100, step=20)
    displayed = chunks[: int(row_limit)]
    st.dataframe(
        [
            {
                "order": chunk.chunk_order,
                "section": section_titles.get(chunk.section_id, chunk.section_id),
                "type": chunk.chunk_type.value,
                "pages": f"{chunk.start_page}-{chunk.end_page}",
                "characters": chunk.character_count,
                "tokens": chunk.token_estimate,
                "quality": chunk.quality_status.value,
                "flags": ", ".join(chunk.quality_flags),
                "manual": chunk.is_manual,
            }
            for chunk in displayed
        ],
        use_container_width=True,
        hide_index=True,
    )
    return displayed


def select_chunk(chunks: list[KnowledgeChunk]) -> KnowledgeChunk:
    options = {f"{chunk.chunk_order}: {chunk.title or chunk.section_id} ({chunk.start_page}-{chunk.end_page})": chunk for chunk in chunks}
    selected = st.selectbox("Select chunk", list(options.keys()))
    return options[selected]


def render_chunk_preview(chunk: KnowledgeChunk, document: DocumentRecord, sections: list[DocumentSection]) -> None:
    section_titles = {section.id: section.title for section in sections}
    st.subheader("Chunk Preview")
    st.write(f"Document: {document.file_name}")
    st.write(f"Section: {section_titles.get(chunk.section_id, chunk.section_id)}")
    st.write(f"Chunk title: {chunk.title or ''}")
    st.write(f"Chunk order: {chunk.chunk_order}")
    st.write(f"Page range: {chunk.start_page}-{chunk.end_page}")
    st.write(f"Characters: {chunk.character_count}")
    st.write(f"Token estimate: {chunk.token_estimate}")
    st.write(f"Content hash: {chunk.content_hash}")
    st.write(f"Quality: {chunk.quality_status.value}")
    st.write(f"Flags: {', '.join(chunk.quality_flags)}")
    st.text_area("Chunk content", chunk.content, height=320, disabled=True, key=f"chunk-preview-{chunk.id}")


def render_chunk_editor(chunk_service: ChunkService, chunk: KnowledgeChunk) -> None:
    st.subheader("Edit Manual Chunk")
    with st.form(f"edit-chunk-{chunk.id}"):
        title = st.text_input("Chunk title", value=chunk.title or "")
        content = st.text_area("Chunk content", value=chunk.content, height=220)
        start_page = st.number_input("Chunk start page", min_value=1, value=chunk.start_page, step=1)
        end_page = st.number_input("Chunk end page", min_value=1, value=chunk.end_page, step=1)
        submitted = st.form_submit_button("Save as Manual Chunk")
    if submitted:
        try:
            chunk_service.update_manual_chunk(chunk.id, title.strip() or None, content, int(start_page), int(end_page))
            st.success("Manual chunk saved.")
        except ValueError as exc:
            st.error(str(exc))
    if chunk.is_manual and st.button("Delete Manual Chunk"):
        chunk_service.delete_manual_chunk(chunk.id)
        st.success("Manual chunk deleted.")


def render_add_chunk_form(chunk_service: ChunkService, document: DocumentRecord, sections: list[DocumentSection]) -> None:
    st.subheader("Add Manual Chunk")
    section_options = {f"{section.title} ({section.start_page}-{section.end_page})": section for section in sections}
    with st.form(f"add-chunk-{document.id}"):
        section_label = st.selectbox("Manual chunk section", list(section_options.keys()))
        title = st.text_input("Manual chunk title")
        content = st.text_area("Manual chunk content", height=180)
        start_page = st.number_input("Manual chunk start page", min_value=1, value=section_options[section_label].start_page, step=1)
        end_page = st.number_input("Manual chunk end page", min_value=1, value=section_options[section_label].end_page, step=1)
        submitted = st.form_submit_button("Add Manual Chunk")
    if submitted:
        try:
            section = section_options[section_label]
            chunk_service.add_manual_chunk(document.id, section.id, title.strip() or None, content, int(start_page), int(end_page))
            st.success("Manual chunk added.")
        except ValueError as exc:
            st.error(str(exc))


def render_embedding_engine(embedding_service: EmbeddingService) -> None:
    st.header("Embedding Engine")
    st.write(openai_api_diagnostics())
    st.write(
        {
            "provider": embedding_service.provider.provider_name(),
            "model": embedding_service.provider.model_name(),
            "dimension": embedding_service.provider.dimension(),
        }
    )
    statuses = embedding_service.list_document_statuses()
    if not statuses:
        st.info("No knowledge chunks available for embedding.")
        return

    st.dataframe(
        [
            {
                "document": status.file_name,
                "chunks": status.chunk_count,
                "embedded": status.embedded,
                "missing": status.missing,
                "stale": status.stale,
            }
            for status in statuses
        ],
        use_container_width=True,
        hide_index=True,
    )


def render_vector_index(index_service: IndexService, embedding_service: EmbeddingService) -> None:
    st.header("Vector Index")
    search_results = []
    try:
        index_service.initialize()
        status = index_service.sync_status()
        statistics = index_service.statistics()
        legacy_status = index_service.legacy_status()
        report = VectorIndexValidator(
            index_service.database_path,
            index_service.vector_store,
            index_service.profile,
            index_service.config.base_collection_name,
        ).validate()
    except RuntimeError as exc:
        st.error(str(exc))
        return

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total embeddings", status.total_embeddings)
    col2.metric("Indexed", status.indexed)
    col3.metric("Missing", status.missing)
    col4.metric("Stale", status.stale)
    st.write(
        {
            "base collection name": status.base_collection_name,
            "active physical collection": status.collection_name,
            "provider": status.provider,
            "model": status.model,
            "dimension": status.dimension,
            "distance metric": status.distance_metric,
            "persistence path": status.persistence_path,
            "orphan vectors": status.orphan,
            "stored vectors": statistics.total_vectors,
            "legacy collection detected": "yes" if legacy_status.detected else "no",
            "legacy migration status": "verified" if legacy_status.migration_verified else legacy_status.blocked_reason or "not migrated",
        }
    )

    action1, action2, action3, action4, action5 = st.columns(5)
    if action1.button("Build Index"):
        summary = index_service.index_all_documents()
        st.session_state["vector_index_summary"] = summary
        st.success(f"Indexed {summary.indexed} vectors.")
    if action2.button("Rebuild Stale"):
        summary = index_service.rebuild_stale()
        st.session_state["vector_index_summary"] = summary
        st.success(f"Rebuilt {summary.reindexed_stale} stale vectors.")
    if action3.button("Refresh Status"):
        st.session_state.pop("vector_index_summary", None)
    if action4.button("Migrate Legacy Collection", disabled=not legacy_status.detected or not legacy_status.profile_matches_active):
        try:
            migrated_status = index_service.migrate_legacy_collection()
            st.session_state["legacy_migration_status"] = migrated_status
            st.success("Legacy collection migration verified.")
        except RuntimeError as exc:
            st.error(str(exc))
    if action5.button("Remove Migrated Legacy Collection", disabled=not legacy_status.migration_verified):
        try:
            index_service.remove_migrated_legacy_collection()
            st.session_state.pop("legacy_migration_status", None)
            st.success("Migrated legacy collection removed.")
        except RuntimeError as exc:
            st.error(str(exc))

    summary = st.session_state.get("vector_index_summary")
    if summary:
        st.write(
            {
                "collection": summary.collection_name,
                "total embeddings": summary.total_embeddings,
                "indexed": summary.indexed,
                "skipped valid": summary.skipped_valid,
                "reindexed stale": summary.reindexed_stale,
                "deleted orphans": summary.deleted_orphans,
                "failed": summary.failed,
            }
        )

    st.write(
        {
            "duplicate vectors": len(report.duplicate_vectors),
            "missing vectors": len(report.missing_vectors),
            "dimension mismatches": len(report.dimension_mismatches),
            "orphan vectors": len(report.orphan_vectors),
            "provider mismatches": len(report.provider_mismatches),
            "model mismatches": len(report.model_mismatches),
            "collection identity mismatches": len(report.collection_identity_mismatches),
        }
    )

    st.subheader("Search Test")
    st.write(openai_api_diagnostics())
    st.write(
        {
            "active physical collection": status.collection_name,
            "provider": status.provider,
            "model": status.model,
            "dimension": status.dimension,
            "distance metric": status.distance_metric,
        }
    )
    query = st.text_input("Query sentence")
    top_k = st.number_input("Top K", min_value=1, max_value=20, value=5, step=1)
    if st.button("Search Test", disabled=not query.strip()):
        try:
            key_resolution = resolve_openai_api_key()
            if not key_resolution.configured:
                raise RuntimeError(MISSING_OPENAI_API_KEY_MESSAGE)
            if not index_service.vector_store.collection_exists():
                raise RuntimeError(f"Active vector collection does not exist: {status.collection_name}")
            query_embedding = embedding_service.provider.embed(query.strip())
            search_results = index_service.search(query_embedding, int(top_k))
        except RuntimeError as exc:
            st.error(str(exc))

    if search_results:
        st.dataframe(
            [
                {
                    "similarity_score": round(result.score, 4),
                    "chunk title": result.metadata.get("chunk_title", ""),
                    "section": result.metadata.get("section_title", ""),
                    "pages": result.metadata.get("page_range", ""),
                    "document": result.metadata.get("file_name", ""),
                }
                for result in search_results
            ],
            use_container_width=True,
            hide_index=True,
        )
        st.caption("Search Test only returns nearest chunks. It does not answer the question.")


def main() -> None:
    settings = get_settings()
    directory_status = initialize_data_directories(settings)
    database_path = get_database_path(settings.database_dir)
    document_service = DocumentService(database_path=database_path, documents_dir=settings.documents_dir)
    structure_service = StructureService(database_path=database_path)
    chunk_service = ChunkService(database_path=database_path)
    embedding_service = EmbeddingService(database_path=database_path)
    vector_index_config = get_vector_index_config()
    embedding_profile = EmbeddingProfile(
        provider=embedding_service.provider.provider_name(),
        model=embedding_service.provider.model_name(),
        dimension=embedding_service.provider.dimension(),
    )
    vector_store = ChromaVectorStore(settings.chroma_dir, embedding_profile, vector_index_config)
    index_service = IndexService(
        database_path=database_path,
        vector_store=vector_store,
        profile=embedding_profile,
        config=vector_index_config,
    )
    document_service.initialize()
    structure_service.initialize()
    chunk_service.initialize()
    embedding_service.initialize()

    st.title("胶粘剂工程师智能体")
    st.subheader("当前阶段：本地文档管理与 PDF 解析元数据")

    st.write("本地数据目录状态")
    st.table(
        [
            {"目录": name, "路径": str(path.relative_to(settings.project_root)), "状态": "可用" if directory_status[name] else "不可用"}
            for name, path in settings.required_data_directories().items()
        ]
    )

    st.write(f"OpenAI API 状态：{'已配置' if settings.openai_api_configured else '未配置'}")
    st.write("当前功能说明")
    st.write("本阶段支持本地 SQLite 文档库、显式同步、分类、可编辑备注、解析元数据保存和单页文本预览。")
    st.warning("OCR、文档切分、知识检索、向量索引、OpenAI 调用、聊天和配方优化尚未实现。")

    render_document_library(document_service, structure_service, chunk_service, embedding_service)
    render_vector_index(index_service, embedding_service)


if __name__ == "__main__":
    main()
