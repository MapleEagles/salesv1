from __future__ import annotations

import html
import logging
import re
import time
from dataclasses import replace

import streamlit as st

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
for logger_name in (
    "src.indexing.rebuild_service",
    "src.services.structure_service",
    "src.services.chunk_service",
    "src.chunking.chunk_builder",
    "src.embedding.embedding_service",
    "src.vector_index.index_service",
    "src.vector_index.chroma_store",
):
    logging.getLogger(logger_name).setLevel(logging.INFO)

from src.config import Settings, get_settings, initialize_data_directories
from src.chat import (
    CHAT_ACTIVE_CONVERSATION_ID_KEY,
    CHAT_IN_PROGRESS_KEY,
    CHAT_MESSAGES_KEY,
    build_chat_answer_display,
    evaluate_chat_workspace_readiness,
    initialize_chat_workspace_state,
    normalize_chat_question,
)
from src.chat.models import ChatAnswerDisplay, ChatConversation, ChatWorkspaceMessage
from src.chat.models import ChatSourceSummary
from src.chat.repository import ChatRepository
from src.chat.service import ChatService, ChatServiceError, ChatValidationError
from src.chat.template_presentation import expected_sections_from_metadata, parse_template_sections
from src.chat.template_service import TemplateBuildResult, TemplateRequestBuilder, TemplateValidationError
from src.chat.templates import DEFAULT_TEMPLATE_ID, AnswerTemplate, get_template, template_catalog
from src.database import get_database_path
from src.comparison.criteria import DEFAULT_CRITERIA_IDS, criteria_catalog
from src.comparison.export import ComparisonExportService, ExportFormat, ExportValidationError, ExportableComparison
from src.comparison.models import ComparisonContext, ComparisonRequest, ComparisonResult
from src.comparison.presentation import STATUS_LABELS, comparison_table_rows, truncate_excerpt
from src.comparison.service import ComparisonService, ComparisonValidationError
from src.customers.models import (
    ACTION_STATUS_LABELS,
    NOTE_TYPE_LABELS,
    PROJECT_STATUS_LABELS,
    ProjectActionItem,
    ProjectApplicationProfile,
    ProjectNote,
)
from src.customers.presentation import (
    action_item_rows,
    comparison_link_rows,
    conversation_link_rows,
    customer_rows,
    deterministic_summary_markdown,
    note_rows,
    project_rows,
)
from src.customers.repository import CustomerRepository
from src.customers.service import (
    CustomerProjectService,
    CustomerProjectServiceError,
    CustomerProjectValidationError,
    action_status_labels,
    comparison_metadata_from_message,
    comparison_title_from_metadata,
    note_type_labels,
    project_status_labels,
)
from src.customers.export import (
    CustomerProjectExportError,
    CustomerProjectExportFile,
    CustomerProjectExportFormat,
    CustomerProjectExportOptions,
    CustomerProjectExportService,
)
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
from src.customers.communications.models import STATUS_LABELS as COMMUNICATION_STATUS_LABELS
from src.customers.communications.presentation import draft_rows
from src.customers.communications.service import CommunicationDraftServiceError, CommunicationDraftValidationError, draft_sources, language_labels, tone_labels
from src.documents.lifecycle_service import DocumentLifecycleResult, DocumentLifecycleService
from src.documents.upload_service import DocumentUploadService, UploadBatchResult, UploadCandidate
from src.embedding.embedding_service import EmbeddingService
from src.embedding.dimensions import latest_embedding_dimension
from src.indexing.index_state import IndexStateService, IndexStalenessStatus
from src.indexing.rebuild_service import IndexRebuildProgress, IndexRebuildRequest, IndexRebuildResult, IndexRebuildService
from src.ingestion.pdf_parser import ParsedPDFDocument
from src.services.document_service import (
    DocumentCategory,
    DocumentRecord,
    DocumentService,
    StoredParseStatus,
    SynchronizationSummary,
    category_to_value,
)
from src.services.chunk_service import ChunkService
from src.services.structure_service import StructureService
from src.structure.models import DocumentSection
from src.chunking.models import ChunkQualityStatus, ChunkType, KnowledgeChunk
from src.embedding.config import MISSING_OPENAI_API_KEY_MESSAGE, openai_api_diagnostics, resolve_openai_api_key
from src.embedding.models import EmbeddingStatus
from src.evaluation.models import RetrievalEvaluationResult, RetrievalEvaluationStatus, RetrievalEvaluationSummary
from src.evaluation.retrieval_evaluator import (
    DEFAULT_DATASET_PATH,
    DEFAULT_RESULTS_DIR,
    RetrievalEvaluator,
    load_evaluation_cases,
    save_evaluation_reports,
    summarize_results,
)
from src.rag.models import RAGRequest, RAGResult
from src.rag.service import AnswerGenerationStageError, PromptBuildStageError, RAGService, RetrievalStageError
from src.retrieval.models import DEFAULT_TITLE_WEIGHT, RetrievalQuery, RetrievalResult, RetrievalValidationReport, RetrievedChunk
from src.retrieval.retriever import Retriever
from src.retrieval.validator import RetrievalValidator
from src.vector_index.active_collection import ActiveCollectionProvider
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
    upload_service: DocumentUploadService,
    lifecycle_service: DocumentLifecycleService,
    index_state_service: IndexStateService,
    rebuild_service: IndexRebuildService,
) -> None:
    st.header("Document Library")
    index_status = index_state_service.get_index_status()
    render_index_status_indicator(index_status)
    render_index_rebuild_shortcut(rebuild_service, index_status, "document_library")
    render_document_import(document_service, upload_service, index_state_service)

    if st.button("Synchronize Document Library", key="document_library_sync_button"):
        summary = document_service.synchronize()
        st.session_state["sync_summary"] = summary
        st.session_state.pop("selected_parsed_document", None)
        if summary.added > 0 or summary.changed > 0 or summary.missing > 0:
            index_state_service.mark_index_stale("library_synchronized_with_changes")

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
    render_document_lifecycle_controls(document_service, lifecycle_service, index_state_service, selected_document)
    render_document_editor(document_service, selected_document)
    render_parse_controls(document_service, selected_document)
    render_document_structure(document_service, structure_service, chunk_service, selected_document)
    render_embedding_engine(embedding_service)


def render_document_import(
    document_service: DocumentService,
    upload_service: DocumentUploadService,
    index_state_service: IndexStateService,
) -> None:
    st.subheader("Import PDF Documents")
    uploaded_files = st.file_uploader(
        "Select one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key="document_upload_files",
    )
    if st.button("Import Documents", type="primary", key="document_upload_import_button"):
        candidates = [
            UploadCandidate(filename=uploaded_file.name, content=uploaded_file.getvalue())
            for uploaded_file in uploaded_files or []
        ]
        if not candidates:
            st.session_state["document_upload_last_result"] = UploadBatchResult(())
            st.warning("Select at least one PDF file before importing.")
        else:
            batch_result = upload_service.import_batch(candidates)
            st.session_state["document_upload_last_result"] = batch_result
            if batch_result.should_synchronize:
                summary = document_service.synchronize()
                st.session_state["sync_summary"] = summary
                st.session_state.pop("selected_parsed_document", None)
                index_state_service.mark_index_stale("documents_uploaded")
                st.success(f"Imported {batch_result.successful_count} PDF file(s) and synchronized the document library.")
            else:
                st.warning("No files were imported. Document library synchronization was not run.")

    batch_result = st.session_state.get("document_upload_last_result")
    if batch_result:
        render_upload_batch_result(batch_result)


def render_upload_batch_result(batch_result: UploadBatchResult) -> None:
    st.dataframe(
        [
            {
                "Original filename": result.original_filename,
                "Status": result.status.value,
                "Stored filename": result.final_filename or "",
                "Relative destination": result.relative_path or "",
                "Reason": result.reason or "",
            }
            for result in batch_result.results
        ],
        width="stretch",
        hide_index=True,
    )


def render_index_status_indicator(status: IndexStalenessStatus) -> None:
    if st.session_state.get("index_rebuild_in_progress"):
        st.info("Vector index rebuild is in progress.")
        return
    if status.stale:
        details = f" Reason: {status.reason or 'document_library_changed'}."
        if status.changed_at:
            details += f" Changed at: {status.changed_at}."
        st.warning(f"Vector index may be out of date because the document library changed.{details} Go to Vector Index and rebuild the index.")
    else:
        message = "Vector index is up to date."
        if status.active_generation:
            message += f" Active generation: {status.active_generation}."
        if status.last_indexed_at:
            message += f" Last indexed at: {status.last_indexed_at}."
        st.success(message)


def render_index_rebuild_shortcut(
    rebuild_service: IndexRebuildService,
    index_status: IndexStalenessStatus,
    key_prefix: str,
) -> None:
    if index_status.stale:
        st.subheader("Vector Index Rebuild")
        st.caption("The document library changed. Rebuild explicitly when you are ready; this will not run automatically.")
        render_index_rebuild_action(rebuild_service, "Rebuild Vector Index", key_prefix)
    else:
        with st.expander("Vector Index Rebuild", expanded=False):
            st.caption("The vector index is currently marked fresh. You can rebuild manually if needed.")
            render_index_rebuild_action(rebuild_service, "Rebuild Anyway", key_prefix)
    render_index_rebuild_last_result()


def render_index_rebuild_action(
    rebuild_service: IndexRebuildService,
    label: str,
    key_prefix: str,
) -> None:
    in_progress = bool(st.session_state.get("index_rebuild_in_progress", False))
    clicked = st.button(
        label,
        type="primary" if label == "Rebuild Vector Index" else "secondary",
        disabled=in_progress,
        key=f"{key_prefix}_index_rebuild_button",
    )
    if not clicked:
        return
    run_index_rebuild_with_session_guard(rebuild_service)


def run_index_rebuild_with_session_guard(rebuild_service: IndexRebuildService) -> IndexRebuildResult | None:
    if st.session_state.get("index_rebuild_in_progress"):
        st.info("Vector index rebuild is already in progress.")
        return None
    st.session_state["index_rebuild_in_progress"] = True
    st.session_state["index_rebuild_last_error"] = None
    try:
        result = execute_index_rebuild(rebuild_service)
        st.session_state["index_rebuild_last_result"] = result
        if result.success:
            st.success("Vector index rebuild completed from staging. Index status is fresh.")
        else:
            st.error("Last rebuild failed. The previous active index was preserved.")
        return result
    finally:
        st.session_state["index_rebuild_in_progress"] = False


def execute_index_rebuild(rebuild_service: IndexRebuildService) -> IndexRebuildResult:
    progress = st.progress(0, text="Preparing vector index rebuild...")
    status_box = st.empty()

    def progress_callback(event: IndexRebuildProgress) -> None:
        status_box.caption(event.message)
        if event.percent is not None:
            progress.progress(min(100, max(0, int(event.percent * 100))), text=event.message)

    result = rebuild_service.rebuild(IndexRebuildRequest(force=True), progress_callback=progress_callback)
    progress.progress(100, text="Vector index rebuild finished." if result.success else "Vector index rebuild stopped.")
    return result


def render_index_rebuild_last_result() -> None:
    result = st.session_state.get("index_rebuild_last_result")
    if not result:
        return
    render_index_rebuild_result(result)


def render_index_rebuild_result(result: IndexRebuildResult) -> None:
    st.subheader("Last Rebuild Result")
    if result.success:
        st.success("Vector index is up to date after staging activation.")
    else:
        st.error("Last rebuild failed. The previous active index was preserved.")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Documents discovered", result.total_documents_discovered)
    col2.metric("Documents indexed", result.successfully_indexed_documents)
    col3.metric("Documents skipped", result.skipped_documents)
    col4.metric("Documents failed", result.failed_documents)
    col5, col6, col7 = st.columns(3)
    col5.metric("Chunks built", result.total_chunks)
    col6.metric("Duration", f"{result.elapsed_seconds:.1f}s")
    col7.metric("Index status", "Fresh" if result.index_marked_fresh else "Stale")
    gen1, gen2, gen3 = st.columns(3)
    gen1.metric("Previous generation", result.active_generation - 1 if result.activation_success else result.active_generation)
    gen2.metric("Activated generation", result.active_generation if result.activation_success else "Not activated")
    gen3.metric("Activation", "Committed" if result.activation_success else "Not committed")
    st.write(
        {
            "embedding provider": result.embedding_provider,
            "embedding model": result.embedding_model,
            "staging collection": result.staging_collection or "",
            "activated collection": result.activated_collection or "",
            "previous active collection": result.previous_active_collection or "",
            "started at": result.started_at,
            "completed at": result.completed_at,
            "expected documents": result.expected_documents,
            "actual indexed documents": result.actual_indexed_documents,
            "expected vector records": result.expected_vector_records,
            "actual vector records": result.actual_vector_records,
            "abandoned staging cleaned": result.abandoned_staging_cleaned,
        }
    )
    if result.cleanup_warnings:
        st.warning("Post-activation cleanup warning: " + " | ".join(result.cleanup_warnings))
    if result.index_summary:
        with st.expander("Vector write summary", expanded=False):
            st.write(
                {
                    "total embeddings": result.index_summary.total_embeddings,
                    "indexed": result.index_summary.indexed,
                    "skipped valid": result.index_summary.skipped_valid,
                    "reindexed stale": result.index_summary.reindexed_stale,
                    "deleted orphans": result.index_summary.deleted_orphans,
                    "failed": result.index_summary.failed,
                }
            )
    if result.warnings:
        for warning in result.warnings:
            st.warning(warning)
    if result.errors:
        with st.expander("Rebuild errors", expanded=True):
            for error in result.errors:
                st.error(f"{error.stage}: {error.message}")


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
                "category": category_to_value(document.category),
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
        width="stretch",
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
            {"field": "category", "value": category_to_value(document.category)},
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


def render_document_lifecycle_controls(
    document_service: DocumentService,
    lifecycle_service: DocumentLifecycleService,
    index_state_service: IndexStateService,
    document: DocumentRecord,
) -> None:
    st.subheader("Document Lifecycle")
    st.caption(f"Current enabled state: {'Enabled' if document.is_enabled else 'Disabled'}")
    state_col1, state_col2 = st.columns(2)
    if state_col1.button("Enable document", disabled=document.is_enabled, key=f"document_lifecycle_enable_{document.id}"):
        result = lifecycle_service.update_document_enabled(document, True)
        render_lifecycle_result(result)
        if result.index_marked_stale:
            index_state_service.mark_index_stale("document_enabled_changed")
    if state_col2.button("Disable document", disabled=not document.is_enabled, key=f"document_lifecycle_disable_{document.id}"):
        result = lifecycle_service.update_document_enabled(document, False)
        render_lifecycle_result(result)
        if result.index_marked_stale:
            index_state_service.mark_index_stale("document_enabled_changed")

    with st.form(f"document_lifecycle_category_{document.id}"):
        category = st.text_input("Document category", value=category_to_value(document.category), key=f"document_lifecycle_category_input_{document.id}")
        category_submitted = st.form_submit_button("Update Document Category", key=f"document_lifecycle_category_submit_{document.id}")
    if category_submitted:
        result = lifecycle_service.update_document_category(document, category)
        render_lifecycle_result(result)
        if result.index_marked_stale:
            index_state_service.mark_index_stale("document_category_changed")

    if lifecycle_service.can_delete_document(document):
        confirm = st.checkbox(
            "I understand this will permanently delete the uploaded PDF.",
            key=f"document_lifecycle_delete_confirm_{document.id}",
        )
        if st.button(
            "Delete Uploaded Document",
            disabled=not confirm,
            key=f"document_lifecycle_delete_button_{document.id}",
        ):
            result = lifecycle_service.delete_uploaded_document(document)
            if result.success:
                try:
                    summary = document_service.synchronize()
                except RuntimeError as exc:
                    st.error(f"Uploaded PDF was deleted, but synchronization failed: {clean_ui_error(exc)}")
                    index_state_service.mark_index_stale("document_deleted")
                else:
                    st.session_state["sync_summary"] = summary
                    st.session_state.pop("selected_parsed_document", None)
                    index_state_service.mark_index_stale("document_deleted")
                    st.success("Uploaded PDF deleted and document library synchronized.")
                    render_sync_summary(summary)
            else:
                render_lifecycle_result(result)
    else:
        st.info("Only documents imported through the upload interface can be deleted here.")


def render_lifecycle_result(result: DocumentLifecycleResult) -> None:
    if result.success and result.status.value != "Unchanged":
        st.success(result.message)
    elif result.success:
        st.info(result.message)
    else:
        st.error(result.message)


def render_sync_summary(summary: SynchronizationSummary) -> None:
    st.write(
        {
            "discovered": summary.discovered,
            "added": summary.added,
            "changed": summary.changed,
            "unchanged": summary.unchanged,
            "missing": summary.missing,
            "errors": summary.errors,
        }
    )


def render_document_editor(document_service: DocumentService, document: DocumentRecord) -> None:
    st.subheader("Editable Notes")
    with st.form(f"edit-{document.id}"):
        notes = st.text_area("Notes", value=document.notes or "", height=120)
        submitted = st.form_submit_button("Save Editable Metadata")

    if submitted:
        document_service.update_editable_fields(
            document_id=document.id,
            category=document.category,
            is_enabled=document.is_enabled,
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
                width="stretch",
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
        width="stretch",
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
                width="stretch",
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
        width="stretch",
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
        width="stretch",
        hide_index=True,
    )


def render_vector_index(
    index_service: IndexService,
    embedding_service: EmbeddingService,
    index_state_service: IndexStateService,
    rebuild_service: IndexRebuildService,
) -> None:
    st.header("Vector Index")
    render_index_status_indicator(index_state_service.get_index_status())
    search_results = []
    try:
        index_service.initialize()
        status = index_service.sync_status()
        statistics = index_service.statistics()
        legacy_status = index_service.legacy_status()
        index_status = index_state_service.get_index_status()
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
            "active generation": index_status.active_generation,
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
    rebuild_in_progress = bool(st.session_state.get("index_rebuild_in_progress", False))
    if action1.button("Build Index", disabled=rebuild_in_progress, key="vector_index_build_button"):
        result = run_index_rebuild_with_session_guard(rebuild_service)
        if result and result.index_summary:
            st.session_state["vector_index_summary"] = result.index_summary
    if action2.button("Rebuild Stale", disabled=rebuild_in_progress, key="vector_index_rebuild_stale_button"):
        result = run_index_rebuild_with_session_guard(rebuild_service)
        if result and result.index_summary:
            st.session_state["vector_index_summary"] = result.index_summary
    if action3.button("Refresh Status", key="vector_index_refresh_status_button"):
        st.session_state.pop("vector_index_summary", None)
    if action4.button(
        "Migrate Legacy Collection",
        disabled=not legacy_status.detected or not legacy_status.profile_matches_active,
        key="vector_index_migrate_legacy_button",
    ):
        try:
            migrated_status = index_service.migrate_legacy_collection()
            st.session_state["legacy_migration_status"] = migrated_status
            st.success("Legacy collection migration verified.")
        except RuntimeError as exc:
            st.error(str(exc))
    if action5.button(
        "Remove Migrated Legacy Collection",
        disabled=not legacy_status.migration_verified,
        key="vector_index_remove_legacy_button",
    ):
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
                "staging or active collection": summary.collection_name,
                "total embeddings": summary.total_embeddings,
                "indexed": summary.indexed,
                "skipped valid": summary.skipped_valid,
                "reindexed stale": summary.reindexed_stale,
                "deleted orphans": summary.deleted_orphans,
                "failed": summary.failed,
            }
        )
    render_index_rebuild_last_result()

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
    if embedding_service.provider.provider_name() == "openai":
        st.write(openai_api_diagnostics())
    else:
        st.write({"Embedding provider": "Ollama local", "OpenAI API required": "No"})
    st.write(
        {
            "active physical collection": status.collection_name,
            "provider": status.provider,
            "model": status.model,
            "dimension": status.dimension,
            "distance metric": status.distance_metric,
        }
    )
    query = st.text_input("Query sentence", key="vector_index_query_sentence")
    top_k = st.number_input("Top K", min_value=1, max_value=20, value=5, step=1, key="vector_index_top_k")
    if st.button("Search Test", disabled=not query.strip(), key="vector_index_search_test_button"):
        try:
            key_resolution = resolve_openai_api_key()
            if embedding_service.provider.provider_name() == "openai" and not key_resolution.configured:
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
            width="stretch",
            hide_index=True,
        )
        st.caption("Search Test only returns nearest chunks. It does not answer the question.")


def render_retrieval_engine(
    retriever: Retriever,
    document_service: DocumentService,
    structure_service: StructureService,
) -> None:
    st.header("Retrieval Engine")
    st.caption("Evidence retrieval only. No answer generation, chat, RAG, or prompt construction is performed.")
    documents = document_service.list_documents()
    document_options = {f"{document.file_name} ({document.id})": document.id for document in documents}
    section_options: dict[str, str] = {}
    for document in documents:
        for section in structure_service.list_sections(document.id):
            section_options[f"{document.file_name} / {section.title} ({section.id})"] = section.id

    with st.form("retrieval_form", clear_on_submit=False):
        selected_document_labels = st.multiselect(
            "Document filter",
            list(document_options.keys()),
            key="retrieval_document_filter",
        )
        selected_section_labels = st.multiselect(
            "Section filter",
            list(section_options.keys()),
            key="retrieval_section_filter",
        )
        selected_chunk_types = tuple(
            st.multiselect(
                "Chunk type filter",
                [item.value for item in ChunkType],
                key="retrieval_chunk_type_filter",
            )
        )

        query_text = st.text_area("Retrieval query", height=100, key="retrieval_query_text")
        col1, col2, col3, col4 = st.columns(4)
        top_k = col1.number_input("Top K", min_value=1, max_value=20, value=5, step=1, key="retrieval_top_k")
        fetch_k = col2.number_input("Fetch K", min_value=1, max_value=100, value=20, step=1, key="retrieval_fetch_k")
        minimum_similarity = col3.slider(
            "Minimum similarity",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05,
            key="retrieval_minimum_similarity",
        )
        title_weight = col4.slider(
            "Title Weight",
            min_value=0.0,
            max_value=0.3,
            value=DEFAULT_TITLE_WEIGHT,
            step=0.01,
            key="retrieval_title_weight",
        )
        include_neighbors = st.checkbox("Include neighboring chunks", value=False, key="retrieval_include_neighbors")
        submitted = st.form_submit_button(
            "Run Retrieval",
            type="primary",
            width="stretch",
            key="retrieval_run_button",
        )

    selected_document_ids = tuple(document_options[label] for label in selected_document_labels)
    selected_section_ids = tuple(section_options[label] for label in selected_section_labels)

    if submitted:
        cleaned_query = query_text.strip()
        if not cleaned_query:
            st.session_state["retrieval_last_query"] = ""
            st.session_state["retrieval_last_result"] = None
            st.session_state["retrieval_last_error"] = "Enter a retrieval query."
            st.session_state.pop("retrieval_last_validation", None)
            st.session_state.pop("retrieval_last_elapsed_ms", None)
        else:
            query = RetrievalQuery(
                text=cleaned_query,
                top_k=int(top_k),
                fetch_k=int(fetch_k),
                minimum_similarity=float(minimum_similarity),
                document_ids=selected_document_ids or None,
                section_ids=selected_section_ids or None,
                chunk_types=selected_chunk_types or None,
                include_neighbors=include_neighbors,
                title_weight=float(title_weight),
            )
            try:
                started_at = time.perf_counter()
                with st.spinner("Retrieving evidence..."):
                    result = retriever.retrieve(query)
                elapsed_ms = (time.perf_counter() - started_at) * 1000
                validation = RetrievalValidator(retriever.database_path, retriever.profile).validate(result)
            except (RuntimeError, ValueError, OSError, sqlite3.Error) as exc:
                st.session_state["retrieval_last_result"] = None
                st.session_state["retrieval_last_error"] = clean_ui_error(exc)
                st.session_state.pop("retrieval_last_validation", None)
                st.session_state.pop("retrieval_last_elapsed_ms", None)
            else:
                st.session_state["retrieval_last_query"] = cleaned_query
                st.session_state["retrieval_last_result"] = result
                st.session_state["retrieval_last_error"] = None
                st.session_state["retrieval_last_validation"] = validation
                st.session_state["retrieval_last_elapsed_ms"] = elapsed_ms

    error_message = st.session_state.get("retrieval_last_error")
    result = st.session_state.get("retrieval_last_result")
    validation = st.session_state.get("retrieval_last_validation")
    if not result:
        if error_message == "Enter a retrieval query.":
            st.warning(error_message)
        elif error_message:
            st.error(f"Retrieval failed: {error_message}")
        return

    elapsed_ms = st.session_state.get("retrieval_last_elapsed_ms")
    render_retrieval_summary(result, elapsed_ms)
    if result.diagnostics.status.value not in {"success", "no_results"}:
        st.error(result.diagnostics.message)
        render_retrieval_diagnostics(result, validation)
        return
    if not result.chunks:
        st.info("No relevant chunks found.")
        render_retrieval_diagnostics(result, validation)
        return

    render_retrieval_results_table(result)
    render_retrieval_result_cards(result)
    render_retrieval_diagnostics(result, validation)


def render_retrieval_summary(result: RetrievalResult, elapsed_ms: float | None) -> None:
    st.subheader("Retrieval Summary")
    st.markdown(f"**Query:**\n\n{result.query.text.strip()}")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Top K", result.query.top_k)
    col2.metric("Fetch K", result.query.fetch_k)
    col3.metric("Returned", f"{result.diagnostics.returned} / {result.diagnostics.fetched}")
    col4.metric("Elapsed", f"{elapsed_ms:.0f} ms" if elapsed_ms is not None else "N/A")
    col5, col6, col7 = st.columns(3)
    col5.metric("Provider", result.diagnostics.active_provider or "N/A")
    col6.metric("Model", result.diagnostics.active_model or "N/A")
    col7.metric("Vector Profile", f"{result.diagnostics.active_provider or 'N/A'} / {result.diagnostics.active_dimension or 'N/A'}")


def render_retrieval_results_table(result: RetrievalResult) -> None:
    st.subheader("Top Results")
    st.dataframe(
        [
            {
                "Rank": chunk.rank,
                "Final Score": round(chunk.final_score if chunk.final_score is not None else chunk.similarity_score, 4),
                "Vector Score": round(chunk.vector_score if chunk.vector_score is not None else chunk.similarity_score, 4),
                "Title Score": round(chunk.title_score, 4),
                "Raw Distance": round(chunk.raw_distance, 4),
                "Document": chunk.document_title,
                "Section": chunk.section_title,
                "Pages": chunk.metadata.get("page_range", ""),
                "Chunk Type": chunk.chunk_type,
            }
            for chunk in sorted(result.chunks, key=lambda item: item.rank)
        ],
        width="stretch",
        hide_index=True,
    )


def render_retrieval_result_cards(result: RetrievalResult) -> None:
    st.subheader("Result Details")
    for chunk in sorted(result.chunks, key=lambda item: item.rank):
        title = chunk.section_title or chunk.document_title or chunk.chunk_id
        with st.expander(f"#{chunk.rank} {title}", expanded=chunk.rank == 1):
            render_retrieval_result_card(chunk, result.query.text)


def render_retrieval_result_card(chunk: RetrievedChunk, query_text: str) -> None:
    col1, col2, col3 = st.columns(3)
    col1.metric("Final Score", f"{(chunk.final_score if chunk.final_score is not None else chunk.similarity_score):.4f}")
    col2.metric("Vector Score", f"{(chunk.vector_score if chunk.vector_score is not None else chunk.similarity_score):.4f}")
    col3.metric("Title Score", f"{chunk.title_score:.4f}")
    st.caption(f"Raw distance: {chunk.raw_distance:.4f} | Chunk type: {chunk.chunk_type}")
    st.markdown(f"**Document:** {chunk.document_title}")
    st.markdown(f"**Pages:** {chunk.metadata.get('page_range', '')}")
    st.markdown(f"**Chunk ID:** `{chunk.chunk_id}`")
    st.markdown(f"**Section ID:** `{chunk.section_id}`")
    with st.expander("Metadata", expanded=False):
        st.dataframe([chunk.metadata], width="stretch", hide_index=True)
    if st.button("Copy Evidence", key=f"retrieval_copy_evidence_{chunk.chunk_id}"):
        st.session_state["retrieval_copy_buffer"] = chunk.text
        st.success("Evidence text is shown below for copying.")
    if st.session_state.get("retrieval_copy_buffer") == chunk.text:
        st.code(chunk.text, language="text")
    st.markdown("**Evidence Text**")
    st.markdown(highlight_query_terms(chunk.text, query_text), unsafe_allow_html=True)
    for neighbor in chunk.neighbors:
        with st.expander(f"{neighbor.direction.title()} neighbor: {neighbor.chunk_id}", expanded=False):
            st.markdown(f"**Section ID:** `{neighbor.section_id}`")
            st.markdown(f"**Chunk Type:** {neighbor.chunk_type}")
            st.markdown(highlight_query_terms(neighbor.text, query_text), unsafe_allow_html=True)


def render_retrieval_diagnostics(
    result: RetrievalResult,
    validation: RetrievalValidationReport | None,
) -> None:
    with st.expander("Diagnostics", expanded=False):
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Fetched", result.diagnostics.fetched)
        col2.metric("Filtered", result.diagnostics.after_filters)
        col3.metric("Deduplicated", result.diagnostics.after_deduplication)
        col4.metric("Returned", result.diagnostics.returned)
        col_section1, col_section2 = st.columns(2)
        col_section1.metric("Unique Sections", result.diagnostics.unique_sections)
        col_section2.metric("Section Duplicates Removed", result.diagnostics.section_duplicates_removed)
        col_profile1, col_profile2, col_profile3, col_profile4 = st.columns(4)
        col_profile1.metric("Provider Dimension Before Embed", result.diagnostics.provider_dimension_before_embed or "N/A")
        col_profile2.metric("Query Dimension", result.diagnostics.query_embedding_dimension or "N/A")
        col_profile3.metric("Active Profile Dimension", result.diagnostics.active_dimension or "N/A")
        col_profile4.metric("Stored Dimension", result.diagnostics.active_collection_stored_dimension or "N/A")
        col_collection1, col_collection2, col_collection3 = st.columns(3)
        col_collection1.metric("Collection Count", result.diagnostics.chroma_collection_count if result.diagnostics.chroma_collection_count is not None else "N/A")
        col_collection2.metric("Raw Returned", result.diagnostics.raw_returned)
        col_collection3.metric("Active Collection", result.diagnostics.active_collection_name or "N/A")
        if validation:
            col5, col6, col7, col8 = st.columns(4)
            col5.metric("Validation", "OK" if validation.is_valid else "Check")
            col6.metric("Duplicates", len(validation.duplicate_results))
            col7.metric("Ranking Errors", len(validation.invalid_ranking_order))
            col8.metric("Profile Mismatch", len(validation.profile_mismatches))
            col9, col10, col11 = st.columns(3)
            col9.metric("Missing Chunks", len(validation.missing_chunk_ids))
            col10.metric("Missing Sections", len(validation.missing_sections))
            col11.metric("Missing Documents", len(validation.missing_documents))


def highlight_query_terms(text: str, query_text: str) -> str:
    escaped_text = html.escape(text)
    terms = sorted({term.lower() for term in re.findall(r"[\w\u4e00-\u9fff]+", query_text) if len(term) >= 2}, key=len, reverse=True)
    for term in terms[:12]:
        escaped_term = html.escape(term)
        escaped_text = re.sub(
            re.escape(escaped_term),
            lambda match: f"<mark>{match.group(0)}</mark>",
            escaped_text,
            flags=re.IGNORECASE,
        )
    return escaped_text.replace("\n", "<br>")


def clean_ui_error(exc: BaseException) -> str:
    message = str(exc).strip().splitlines()[0] if str(exc).strip() else "Unexpected retrieval error."
    return message


def render_customer_projects_workspace(
    project_service: CustomerProjectService,
    chat_service: ChatService,
    export_service: CustomerProjectExportService,
    communication_service: CommunicationDraftService,
) -> None:
    st.header("Customer Projects")
    st.caption("Local customer application workspace. This page stores project context and links to existing conversations or comparisons without running RAG automatically.")
    st.session_state.setdefault("customer_projects_last_error", None)
    st.session_state.setdefault("customer_projects_last_notice", None)
    try:
        customers = project_service.list_customers()
    except RuntimeError as exc:
        st.error(clean_ui_error(exc))
        return

    notice = st.session_state.get("customer_projects_last_notice")
    error = st.session_state.get("customer_projects_last_error")
    if notice:
        st.success(str(notice))
        st.session_state["customer_projects_last_notice"] = None
    if error:
        st.error(str(error))
        st.session_state["customer_projects_last_error"] = None

    render_customer_create_form(project_service)
    if customers:
        st.dataframe(customer_rows(customers), width="stretch", hide_index=True)
    else:
        st.info("Create a customer before adding projects.")
        return

    customer_options = {
        f"{customer.name} ({customer.project_count} project(s), {customer.id[-6:]})": customer
        for customer in customers
    }
    selected_customer_label = st.selectbox(
        "Select customer",
        list(customer_options),
        key="customer_projects_customer_selector",
    )
    selected_customer = customer_options[selected_customer_label]
    render_customer_edit_delete_controls(project_service, selected_customer.id, selected_customer.name)
    render_project_create_form(project_service, selected_customer.id)

    projects = project_service.list_projects(selected_customer.id)
    if projects:
        st.dataframe(project_rows(projects), width="stretch", hide_index=True)
    else:
        st.info("No projects for this customer yet.")
        return

    project_options = {f"{project.title} ({PROJECT_STATUS_LABELS[project.status]}, {project.id[-6:]})": project for project in projects}
    selected_project_label = st.selectbox(
        "Select project",
        list(project_options),
        key="customer_projects_project_selector",
    )
    selected_project = project_options[selected_project_label]
    try:
        summary = project_service.assemble_summary(selected_project.id)
    except RuntimeError as exc:
        st.error(clean_ui_error(exc))
        return

    overview_tab, profile_tab, links_tab, notes_tab, actions_tab, drafts_tab, summary_tab = st.tabs(
        ["Overview", "Application Profile", "Links", "Notes", "Action Items", "Communication Drafts", "Summary"]
    )
    with overview_tab:
        render_project_overview_controls(project_service, selected_project)
    with profile_tab:
        render_project_profile_controls(project_service, selected_project.id, summary.profile)
    with links_tab:
        render_project_link_controls(project_service, chat_service, selected_project.id, summary)
    with notes_tab:
        render_project_notes_controls(project_service, selected_project.id, summary.notes)
    with actions_tab:
        render_project_action_controls(project_service, selected_project.id, summary.action_items)
    with drafts_tab:
        render_customer_communication_drafts(communication_service, chat_service, selected_project.id, summary)
    with summary_tab:
        st.markdown(deterministic_summary_markdown(summary))
        render_project_export_controls(export_service, selected_project.id)


def render_customer_create_form(project_service: CustomerProjectService) -> None:
    with st.expander("Create customer", expanded=False):
        with st.form("customer_projects_create_customer_form", clear_on_submit=True):
            name = st.text_input("Customer or company name", key="customer_projects_create_customer_name")
            company_name = st.text_input("Company name", key="customer_projects_create_company_name")
            contact_name = st.text_input("Contact name", key="customer_projects_create_contact_name")
            email = st.text_input("Email", key="customer_projects_create_email")
            phone = st.text_input("Phone", key="customer_projects_create_phone")
            notes = st.text_area("Notes", height=90, key="customer_projects_create_notes")
            submitted = st.form_submit_button("Create Customer", type="primary", width="stretch", key="customer_projects_create_customer_button")
        if submitted:
            try:
                project_service.create_customer(name, company_name, contact_name, email, phone, notes)
                st.session_state["customer_projects_last_notice"] = "Customer created."
                st.rerun()
            except (CustomerProjectValidationError, RuntimeError) as exc:
                st.warning(clean_ui_error(exc))


def render_customer_edit_delete_controls(project_service: CustomerProjectService, customer_id: str, customer_name: str) -> None:
    with st.expander("Edit or delete selected customer", expanded=False):
        customer = next((item for item in project_service.list_customers() if item.id == customer_id), None)
        if customer is None:
            st.warning("Selected customer was not found.")
            return
        with st.form(f"customer_projects_edit_customer_form_{customer_id}", clear_on_submit=False):
            name = st.text_input("Customer name", value=customer.name, key=f"customer_projects_edit_customer_name_{customer_id}")
            company_name = st.text_input("Edit company name", value=customer.company_name, key=f"customer_projects_edit_company_name_{customer_id}")
            contact_name = st.text_input("Edit contact name", value=customer.contact_name, key=f"customer_projects_edit_contact_name_{customer_id}")
            email = st.text_input("Edit email", value=customer.email, key=f"customer_projects_edit_email_{customer_id}")
            phone = st.text_input("Edit phone", value=customer.phone, key=f"customer_projects_edit_phone_{customer_id}")
            notes = st.text_area("Edit customer notes", value=customer.notes, height=90, key=f"customer_projects_edit_notes_{customer_id}")
            submitted = st.form_submit_button("Save Customer", width="stretch", key=f"customer_projects_save_customer_button_{customer_id}")
        if submitted:
            try:
                project_service.update_customer(customer_id, name, company_name, contact_name, email, phone, notes)
                st.session_state["customer_projects_last_notice"] = "Customer saved."
                st.rerun()
            except (CustomerProjectValidationError, RuntimeError) as exc:
                st.warning(clean_ui_error(exc))

        st.warning(f"Delete customer: {customer_name}. Customers with projects are blocked from deletion.")
        confirm = st.checkbox(
            "I understand this deletes only this customer record and never deletes chats, comparisons, documents, or vector data.",
            key=f"customer_projects_delete_customer_confirm_{customer_id}",
        )
        if st.button(
            "Delete Customer",
            key=f"customer_projects_delete_customer_button_{customer_id}",
            disabled=not confirm,
        ):
            try:
                project_service.delete_customer(customer_id)
                st.session_state["customer_projects_last_notice"] = "Customer deleted."
                st.rerun()
            except RuntimeError as exc:
                st.warning(clean_ui_error(exc))


def render_project_create_form(project_service: CustomerProjectService, customer_id: str) -> None:
    with st.expander("Create project", expanded=False):
        status_options = project_status_labels()
        with st.form(f"customer_projects_create_project_form_{customer_id}", clear_on_submit=True):
            title = st.text_input("Project title", key=f"customer_projects_create_project_title_{customer_id}")
            status_label = st.selectbox("Project status", list(status_options), key=f"customer_projects_create_project_status_{customer_id}")
            application = st.text_area("Application summary", height=80, key=f"customer_projects_create_project_application_{customer_id}")
            description = st.text_area("Project description", height=80, key=f"customer_projects_create_project_description_{customer_id}")
            submitted = st.form_submit_button("Create Project", type="primary", width="stretch", key=f"customer_projects_create_project_button_{customer_id}")
        if submitted:
            try:
                project_service.create_project(customer_id, title, status_options[status_label], description, application)
                st.session_state["customer_projects_last_notice"] = "Project created."
                st.rerun()
            except (CustomerProjectValidationError, RuntimeError) as exc:
                st.warning(clean_ui_error(exc))


def render_project_overview_controls(project_service: CustomerProjectService, project) -> None:
    status_options = project_status_labels()
    current_label = PROJECT_STATUS_LABELS[project.status]
    with st.form(f"customer_projects_edit_project_form_{project.id}", clear_on_submit=False):
        title = st.text_input("Edit project title", value=project.title, key=f"customer_projects_edit_project_title_{project.id}")
        status_label = st.selectbox(
            "Edit project status",
            list(status_options),
            index=list(status_options).index(current_label),
            key=f"customer_projects_edit_project_status_{project.id}",
        )
        application = st.text_area("Edit application summary", value=project.application, height=90, key=f"customer_projects_edit_project_application_{project.id}")
        description = st.text_area("Edit project description", value=project.description, height=90, key=f"customer_projects_edit_project_description_{project.id}")
        submitted = st.form_submit_button("Save Project", width="stretch", key=f"customer_projects_save_project_button_{project.id}")
    if submitted:
        try:
            project_service.update_project(project.id, title, status_options[status_label], description, application)
            st.session_state["customer_projects_last_notice"] = "Project saved."
            st.rerun()
        except (CustomerProjectValidationError, RuntimeError) as exc:
            st.warning(clean_ui_error(exc))

    with st.expander("Delete selected project", expanded=False):
        st.warning("Project deletion removes only project-owned profiles, notes, actions, and links.")
        confirm = st.checkbox(
            "I understand this will not delete linked conversations, comparison messages, exports, documents, or vector data.",
            key=f"customer_projects_delete_project_confirm_{project.id}",
        )
        if st.button("Delete Project", key=f"customer_projects_delete_project_button_{project.id}", disabled=not confirm):
            try:
                project_service.delete_project(project.id)
                st.session_state["customer_projects_last_notice"] = "Project deleted."
                st.rerun()
            except RuntimeError as exc:
                st.warning(clean_ui_error(exc))


def render_project_profile_controls(
    project_service: CustomerProjectService,
    project_id: str,
    profile: ProjectApplicationProfile | None,
) -> None:
    profile = profile or ProjectApplicationProfile(project_id=project_id)
    with st.form(f"customer_projects_profile_form_{project_id}", clear_on_submit=False):
        col1, col2 = st.columns(2)
        substrate_a = col1.text_input("Substrate/material A", value=profile.substrate_a, key=f"customer_projects_profile_substrate_a_{project_id}")
        substrate_b = col2.text_input("Substrate/material B", value=profile.substrate_b, key=f"customer_projects_profile_substrate_b_{project_id}")
        surface_condition = st.text_input("Surface condition", value=profile.surface_condition, key=f"customer_projects_profile_surface_condition_{project_id}")
        application_method = st.text_input("Application method", value=profile.application_method, key=f"customer_projects_profile_application_method_{project_id}")
        bond_gap = st.text_input("Bond gap", value=profile.bond_gap, key=f"customer_projects_profile_bond_gap_{project_id}")
        cure_constraints = st.text_area("Cure constraints", value=profile.cure_constraints, height=80, key=f"customer_projects_profile_cure_constraints_{project_id}")
        fixture_time_requirement = st.text_input("Fixture-time requirement", value=profile.fixture_time_requirement, key=f"customer_projects_profile_fixture_time_{project_id}")
        service_temperature = st.text_input("Service-temperature range", value=profile.service_temperature, key=f"customer_projects_profile_service_temperature_{project_id}")
        environmental_exposure = st.text_area("Environmental exposure", value=profile.environmental_exposure, height=80, key=f"customer_projects_profile_environmental_exposure_{project_id}")
        flexibility_requirement = st.text_input("Flexibility requirement", value=profile.flexibility_requirement, key=f"customer_projects_profile_flexibility_{project_id}")
        production_speed = st.text_input("Production speed", value=profile.production_speed, key=f"customer_projects_profile_production_speed_{project_id}")
        production_constraints = st.text_area("Production constraints", value=profile.production_constraints, height=80, key=f"customer_projects_profile_production_constraints_{project_id}")
        regulatory_requirements = st.text_area("Safety/regulatory needs", value=profile.regulatory_requirements, height=80, key=f"customer_projects_profile_regulatory_{project_id}")
        annual_volume = st.text_input("Annual volume", value=profile.annual_volume, key=f"customer_projects_profile_annual_volume_{project_id}")
        additional_context = st.text_area("Additional notes", value=profile.additional_context, height=90, key=f"customer_projects_profile_additional_context_{project_id}")
        submitted = st.form_submit_button("Save Application Profile", type="primary", width="stretch", key=f"customer_projects_profile_save_button_{project_id}")
    if submitted:
        try:
            project_service.save_profile(
                ProjectApplicationProfile(
                    project_id=project_id,
                    substrate_a=substrate_a,
                    substrate_b=substrate_b,
                    surface_condition=surface_condition,
                    application_method=application_method,
                    bond_gap=bond_gap,
                    cure_constraints=cure_constraints,
                    fixture_time_requirement=fixture_time_requirement,
                    service_temperature=service_temperature,
                    environmental_exposure=environmental_exposure,
                    flexibility_requirement=flexibility_requirement,
                    production_speed=production_speed,
                    production_constraints=production_constraints,
                    regulatory_requirements=regulatory_requirements,
                    annual_volume=annual_volume,
                    additional_context=additional_context,
                )
            )
            st.session_state["customer_projects_last_notice"] = "Application profile saved."
            st.rerun()
        except (CustomerProjectValidationError, RuntimeError) as exc:
            st.warning(clean_ui_error(exc))


def render_project_link_controls(project_service: CustomerProjectService, chat_service: ChatService, project_id: str, summary) -> None:
    st.subheader("Linked conversations")
    conversations = chat_service.list_conversations()
    linked_ids = {link.conversation_id for link in summary.conversations}
    available = [conversation for conversation in conversations if conversation.id not in linked_ids]
    conversation_options = {f"{conversation.title} ({conversation.updated_at[:19]}, {conversation.id[-6:]})": conversation.id for conversation in available}
    selected_conversation_labels = st.multiselect(
        "Select existing conversations to link",
        list(conversation_options),
        key=f"customer_projects_conversation_link_selector_{project_id}",
    )
    if st.button("Link Conversations", key=f"customer_projects_link_conversations_button_{project_id}"):
        try:
            for label in selected_conversation_labels:
                project_service.link_conversation(project_id, conversation_options[label])
            st.session_state["customer_projects_last_notice"] = "Conversation links saved."
            st.rerun()
        except RuntimeError as exc:
            st.warning(clean_ui_error(exc))
    if summary.conversations:
        st.dataframe(conversation_link_rows(summary.conversations), width="stretch", hide_index=True)
    for link in summary.conversations:
        if st.button("Unlink Conversation", key=f"customer_projects_unlink_conversation_{project_id}_{link.conversation_id}"):
            project_service.unlink_conversation(project_id, link.conversation_id)
            st.session_state["customer_projects_last_notice"] = "Conversation unlinked."
            st.rerun()

    if st.button("Start Linked Chat", key=f"customer_projects_start_chat_button_{project_id}"):
        try:
            started = project_service.start_project_chat(project_id)
            st.session_state["customer_projects_last_notice"] = f"Created and linked chat: {started.title}"
            st.session_state["customer_projects_chat_prefill_context"] = started.visible_context
            st.rerun()
        except RuntimeError as exc:
            st.warning(clean_ui_error(exc))
    prefill_context = st.session_state.get("customer_projects_chat_prefill_context")
    if prefill_context:
        st.text_area(
            "Visible project context for new chat",
            value=str(prefill_context),
            height=180,
            disabled=True,
            key=f"customer_projects_chat_prefill_preview_{project_id}",
        )

    st.subheader("Linked comparisons")
    saved_comparisons = list_saved_comparison_messages(chat_service)
    comparison_options: dict[str, tuple[ChatConversation, ChatWorkspaceMessage, dict[str, object]]] = {}
    for conversation, message in saved_comparisons:
        metadata = comparison_metadata_from_message(message)
        if metadata is None:
            continue
        message_id = str(message.metadata.get("message_id") or "")
        label = f"{conversation.title} - {message.timestamp[:19]} ({message_id[-6:]})"
        comparison_options[label] = (conversation, message, metadata)
    selected_comparison_label = st.selectbox(
        "Saved comparison to link",
        [""] + list(comparison_options),
        key=f"customer_projects_comparison_link_selector_{project_id}",
    )
    if st.button("Link Saved Comparison", key=f"customer_projects_link_comparison_button_{project_id}") and selected_comparison_label:
        conversation, message, metadata = comparison_options[selected_comparison_label]
        try:
            project_service.link_comparison(
                project_id=project_id,
                title=comparison_title_from_metadata(metadata, selected_comparison_label),
                conversation_id=conversation.id,
                message_id=str(message.metadata.get("message_id") or "") or None,
                metadata=metadata,
            )
            st.session_state["customer_projects_last_notice"] = "Comparison linked."
            st.rerun()
        except RuntimeError as exc:
            st.warning(clean_ui_error(exc))
    if summary.comparisons:
        st.dataframe(comparison_link_rows(summary.comparisons), width="stretch", hide_index=True)
    for link in summary.comparisons:
        if st.button("Unlink Comparison", key=f"customer_projects_unlink_comparison_{project_id}_{link.created_at}_{link.title}"):
            project_service.unlink_comparison(project_id, link.title, link.created_at)
            st.session_state["customer_projects_last_notice"] = "Comparison unlinked."
            st.rerun()

    if st.button("Prepare Product Comparison Prefill", key=f"customer_projects_prepare_comparison_prefill_button_{project_id}"):
        prefill = project_service.comparison_prefill(project_id)
        st.session_state["product_comparison_application_context"] = prefill.application_context
        st.session_state["product_comparison_substrates_materials"] = prefill.substrates_materials
        st.session_state["product_comparison_service_temperature"] = prefill.service_temperature
        st.session_state["product_comparison_cure_constraints"] = prefill.cure_constraints
        st.session_state["product_comparison_process_constraints"] = prefill.process_constraints
        st.session_state["product_comparison_environmental_exposure"] = prefill.environmental_exposure
        st.session_state["product_comparison_customer_priorities"] = prefill.customer_priorities
        st.session_state["product_comparison_additional_notes"] = prefill.additional_notes
        st.success("Product Comparison fields were prefilled. Open Product Comparison and click Compare only when ready.")


def render_project_notes_controls(project_service: CustomerProjectService, project_id: str, notes: tuple[ProjectNote, ...]) -> None:
    st.dataframe(note_rows(notes), width="stretch", hide_index=True) if notes else st.info("No project notes yet.")
    type_options = note_type_labels()
    with st.form(f"customer_projects_note_form_{project_id}", clear_on_submit=True):
        note_type_label = st.selectbox("Note type", list(type_options), key=f"customer_projects_note_type_{project_id}")
        content = st.text_area("Note content", height=100, key=f"customer_projects_note_content_{project_id}")
        submitted = st.form_submit_button("Add Note", type="primary", width="stretch", key=f"customer_projects_add_note_button_{project_id}")
    if submitted:
        try:
            project_service.create_note(project_id, type_options[note_type_label], content)
            st.session_state["customer_projects_last_notice"] = "Note added."
            st.rerun()
        except (CustomerProjectValidationError, RuntimeError) as exc:
            st.warning(clean_ui_error(exc))
    for note in notes:
        with st.expander(f"{NOTE_TYPE_LABELS[note.note_type]} - {note.created_at[:19]}", expanded=False):
            edit_type_label = st.selectbox(
                "Edit note type",
                list(type_options),
                index=list(type_options.values()).index(note.note_type),
                key=f"customer_projects_edit_note_type_{note.id}",
            )
            edit_content = st.text_area("Edit note content", value=note.content, height=100, key=f"customer_projects_edit_note_content_{note.id}")
            col1, col2 = st.columns(2)
            if col1.button("Save Note", key=f"customer_projects_save_note_button_{note.id}"):
                project_service.update_note(note.id, type_options[edit_type_label], edit_content)
                st.session_state["customer_projects_last_notice"] = "Note saved."
                st.rerun()
            if col2.button("Delete Note", key=f"customer_projects_delete_note_button_{note.id}"):
                project_service.delete_note(note.id)
                st.session_state["customer_projects_last_notice"] = "Note deleted."
                st.rerun()


def render_project_action_controls(project_service: CustomerProjectService, project_id: str, action_items: tuple[ProjectActionItem, ...]) -> None:
    st.dataframe(action_item_rows(action_items), width="stretch", hide_index=True) if action_items else st.info("No action items yet.")
    status_options = action_status_labels()
    with st.form(f"customer_projects_action_form_{project_id}", clear_on_submit=True):
        description = st.text_area("Action description", height=80, key=f"customer_projects_action_description_{project_id}")
        status_label = st.selectbox("Action status", list(status_options), key=f"customer_projects_action_status_{project_id}")
        due_date = st.text_input("Due date (YYYY-MM-DD)", key=f"customer_projects_action_due_date_{project_id}")
        submitted = st.form_submit_button("Add Action Item", type="primary", width="stretch", key=f"customer_projects_add_action_button_{project_id}")
    if submitted:
        try:
            project_service.create_action_item(project_id, description, status_options[status_label], due_date)
            st.session_state["customer_projects_last_notice"] = "Action item added."
            st.rerun()
        except (CustomerProjectValidationError, RuntimeError) as exc:
            st.warning(clean_ui_error(exc))
    for item in action_items:
        with st.expander(f"{ACTION_STATUS_LABELS[item.status]} - {item.description[:80]}", expanded=False):
            edit_description = st.text_area("Edit action description", value=item.description, height=80, key=f"customer_projects_edit_action_description_{item.id}")
            edit_status_label = st.selectbox(
                "Edit action status",
                list(status_options),
                index=list(status_options.values()).index(item.status),
                key=f"customer_projects_edit_action_status_{item.id}",
            )
            edit_due_date = st.text_input("Edit due date (YYYY-MM-DD)", value=item.due_date, key=f"customer_projects_edit_action_due_date_{item.id}")
            col1, col2 = st.columns(2)
            if col1.button("Save Action Item", key=f"customer_projects_save_action_button_{item.id}"):
                project_service.update_action_item(item.id, edit_description, status_options[edit_status_label], edit_due_date)
                st.session_state["customer_projects_last_notice"] = "Action item saved."
                st.rerun()
            if col2.button("Delete Action Item", key=f"customer_projects_delete_action_button_{item.id}"):
                project_service.delete_action_item(item.id)
                st.session_state["customer_projects_last_notice"] = "Action item deleted."
                st.rerun()


def render_project_export_controls(export_service: CustomerProjectExportService, project_id: str) -> None:
    st.subheader("Export Project Report")
    include_contact_details = st.checkbox(
        "Include contact details",
        value=False,
        key=f"customer_projects_export_include_contact_details_{project_id}",
    )
    include_transcripts = st.checkbox(
        "Include full linked conversation transcripts",
        value=False,
        key=f"customer_projects_export_include_transcripts_{project_id}",
    )
    cache_key = f"customer_projects_export_files_{project_id}"
    options_key = f"customer_projects_export_options_{project_id}"
    options = CustomerProjectExportOptions(
        include_contact_details=include_contact_details,
        include_full_conversation_transcripts=include_transcripts,
    )
    if st.button(
        "Prepare Project Export Files",
        type="primary",
        width="stretch",
        key=f"customer_projects_prepare_export_button_{project_id}",
    ):
        try:
            report = export_service.build_exportable(project_id, options)
            files = {
                CustomerProjectExportFormat.DOCX: export_service.export(report, CustomerProjectExportFormat.DOCX),
                CustomerProjectExportFormat.PDF: export_service.export(report, CustomerProjectExportFormat.PDF),
                CustomerProjectExportFormat.ACTIONS_CSV: export_service.export(report, CustomerProjectExportFormat.ACTIONS_CSV),
            }
            st.session_state[cache_key] = files
            st.session_state[options_key] = options
            st.success("Project export files are ready.")
        except (CustomerProjectExportError, CustomerProjectServiceError, RuntimeError, ValueError) as exc:
            st.session_state[cache_key] = None
            st.error(clean_ui_error(exc))

    files = st.session_state.get(cache_key)
    prepared_options = st.session_state.get(options_key)
    if not isinstance(files, dict):
        st.caption("Prepare export files to enable downloads. Contact details and full transcripts are excluded by default.")
        return
    if prepared_options != options:
        st.info("Export options changed. Prepare project export files again before downloading.")
        return
    docx_file = files.get(CustomerProjectExportFormat.DOCX)
    pdf_file = files.get(CustomerProjectExportFormat.PDF)
    csv_file = files.get(CustomerProjectExportFormat.ACTIONS_CSV)
    if not all(isinstance(file, CustomerProjectExportFile) for file in (docx_file, pdf_file, csv_file)):
        st.warning("Prepared export files are not available.")
        return
    col1, col2, col3 = st.columns(3)
    col1.download_button(
        "Download DOCX",
        data=docx_file.content,
        file_name=docx_file.filename,
        mime=docx_file.mime_type,
        key=f"customer_projects_download_docx_{project_id}",
        width="stretch",
    )
    col2.download_button(
        "Download PDF",
        data=pdf_file.content,
        file_name=pdf_file.filename,
        mime=pdf_file.mime_type,
        key=f"customer_projects_download_pdf_{project_id}",
        width="stretch",
    )
    col3.download_button(
        "Download Action Items CSV",
        data=csv_file.content,
        file_name=csv_file.filename,
        mime=csv_file.mime_type,
        key=f"customer_projects_download_actions_csv_{project_id}",
        width="stretch",
    )


def render_customer_communication_drafts(
    communication_service: CommunicationDraftService,
    chat_service: ChatService,
    project_id: str,
    summary,
) -> None:
    st.subheader("Customer Communication Drafts")
    st.caption("Generate editable grounded drafts only after an explicit click. No email is sent from this workspace.")
    st.session_state.setdefault(f"customer_projects_communication_in_progress_{project_id}", False)
    st.session_state.setdefault(f"customer_projects_communication_last_generated_{project_id}", None)
    render_communication_generation_controls(communication_service, project_id, summary)
    render_manual_communication_draft_controls(communication_service, project_id)
    drafts = communication_service.list_drafts(project_id)
    if drafts:
        st.dataframe(draft_rows(drafts), width="stretch", hide_index=True)
        render_existing_communication_draft_controls(communication_service, project_id, drafts, summary)
    else:
        st.info("No communication drafts have been saved for this project.")


def render_communication_generation_controls(
    communication_service: CommunicationDraftService,
    project_id: str,
    summary,
) -> None:
    draft_types = {draft_type.display_name: draft_type for draft_type in draft_type_catalog()}
    language_options_map = language_labels()
    tone_options_map = tone_labels()
    conversation_options = {
        f"{link.title or 'Unavailable conversation'} ({link.conversation_id[-6:]})": link.conversation_id
        for link in summary.conversations
        if not link.missing_reference
    }
    comparison_options = {
        f"{link.title} ({link.created_at[:19]})": f"{link.title}|{link.created_at}"
        for link in summary.comparisons
        if not link.malformed_metadata
    }
    with st.form(f"customer_projects_communication_generate_form_{project_id}", clear_on_submit=False):
        selected_type_label = st.selectbox("Draft type", list(draft_types), key=f"customer_projects_communication_draft_type_{project_id}")
        selected_type = draft_types[selected_type_label]
        tone_labels_map = list(tone_options_map)
        default_tone_label = next(label for label, value in tone_options_map.items() if value == selected_type.default_tone)
        tone_label = st.selectbox(
            "Tone",
            tone_labels_map,
            index=tone_labels_map.index(default_tone_label),
            key=f"customer_projects_communication_tone_{project_id}",
        )
        language_label = st.selectbox("Language", list(language_options_map), key=f"customer_projects_communication_language_{project_id}")
        col1, col2 = st.columns(2)
        include_customer_name = col1.checkbox("Include customer name", value=True, key=f"customer_projects_communication_include_customer_name_{project_id}")
        include_company = col2.checkbox("Include company", value=True, key=f"customer_projects_communication_include_company_{project_id}")
        include_profile = col1.checkbox("Include application profile", value=True, key=f"customer_projects_communication_include_profile_{project_id}")
        include_requirements = col2.checkbox("Include customer requirements", value=True, key=f"customer_projects_communication_include_requirements_{project_id}")
        include_risks = col1.checkbox("Include technical risks", value=False, key=f"customer_projects_communication_include_risks_{project_id}")
        include_questions = col2.checkbox("Include open questions", value=True, key=f"customer_projects_communication_include_questions_{project_id}")
        include_decisions = col1.checkbox("Include decisions", value=True, key=f"customer_projects_communication_include_decisions_{project_id}")
        include_actions = col2.checkbox("Include action items", value=True, key=f"customer_projects_communication_include_actions_{project_id}")
        include_internal_notes = st.checkbox("Include internal notes", value=False, key=f"customer_projects_communication_include_internal_notes_{project_id}")
        if include_internal_notes:
            st.warning("Internal notes may not be customer-safe. Review the context preview carefully before generation.")
        selected_conversations = st.multiselect(
            "Linked conversations to summarize",
            list(conversation_options),
            key=f"customer_projects_communication_selected_conversations_{project_id}",
        )
        selected_comparisons = st.multiselect(
            "Linked comparisons to summarize",
            list(comparison_options),
            key=f"customer_projects_communication_selected_comparisons_{project_id}",
        )
        additional_notes = st.text_area("Additional user notes", height=90, key=f"customer_projects_communication_additional_notes_{project_id}")
        options = CommunicationContextOptions(
            include_customer_name=include_customer_name,
            include_company=include_company,
            include_application_profile=include_profile,
            include_customer_requirements=include_requirements,
            include_technical_risks=include_risks,
            include_open_questions=include_questions,
            include_decisions=include_decisions,
            include_action_items=include_actions,
            include_internal_notes=include_internal_notes,
            selected_conversation_ids=tuple(conversation_options[label] for label in selected_conversations),
            selected_comparison_keys=tuple(comparison_options[label] for label in selected_comparisons),
            additional_user_notes=additional_notes,
        )
        try:
            context_preview = communication_service.preview_context(project_id, options)
            st.text_area(
                "Context to be used",
                value=context_preview.visible_context,
                height=220,
                disabled=True,
                key=f"customer_projects_communication_context_preview_{project_id}",
            )
        except (CommunicationDraftValidationError, CommunicationDraftServiceError, RuntimeError, ValueError) as exc:
            st.warning(clean_ui_error(exc))
            context_preview = None
        submitted = st.form_submit_button(
            "Generate Draft",
            type="primary",
            width="stretch",
            key=f"customer_projects_communication_generate_button_{project_id}",
            disabled=bool(st.session_state[f"customer_projects_communication_in_progress_{project_id}"]) or context_preview is None,
        )
    if submitted:
        st.session_state[f"customer_projects_communication_in_progress_{project_id}"] = True
        try:
            request = CommunicationDraftGenerationRequest(
                project_id=project_id,
                draft_type=selected_type.id,
                language=language_options_map[language_label],
                tone=tone_options_map[tone_label],
                context_options=options,
            )
            with st.spinner("Generating grounded customer communication draft..."):
                draft = communication_service.generate_draft(request)
            st.session_state[f"customer_projects_communication_last_generated_{project_id}"] = draft.id
            st.session_state[f"customer_projects_communication_selected_draft_{project_id}"] = draft.id
            st.success("Draft generated and saved.")
            st.rerun()
        except (CommunicationDraftServiceError, CommunicationDraftValidationError, RuntimeError, ValueError) as exc:
            st.error(clean_ui_error(exc))
        finally:
            st.session_state[f"customer_projects_communication_in_progress_{project_id}"] = False


def render_manual_communication_draft_controls(communication_service: CommunicationDraftService, project_id: str) -> None:
    with st.expander("Create manual draft", expanded=False):
        draft_types = {draft_type.display_name: draft_type for draft_type in draft_type_catalog()}
        language_options_map = language_labels()
        tone_options_map = tone_labels()
        with st.form(f"customer_projects_communication_manual_form_{project_id}", clear_on_submit=True):
            title = st.text_input("Manual draft title", key=f"customer_projects_communication_manual_title_{project_id}")
            subject = st.text_input("Manual subject", key=f"customer_projects_communication_manual_subject_{project_id}")
            body = st.text_area("Manual body", height=180, key=f"customer_projects_communication_manual_body_{project_id}")
            draft_type_label = st.selectbox("Manual draft type", list(draft_types), key=f"customer_projects_communication_manual_type_{project_id}")
            language_label = st.selectbox("Manual language", list(language_options_map), key=f"customer_projects_communication_manual_language_{project_id}")
            tone_label = st.selectbox("Manual tone", list(tone_options_map), key=f"customer_projects_communication_manual_tone_{project_id}")
            submitted = st.form_submit_button("Create Manual Draft", width="stretch", key=f"customer_projects_communication_manual_button_{project_id}")
        if submitted:
            try:
                draft = communication_service.create_manual_draft(
                    project_id=project_id,
                    draft_type=draft_types[draft_type_label].id,
                    title=title,
                    subject=subject,
                    body=body,
                    language=language_options_map[language_label],
                    tone=tone_options_map[tone_label],
                )
                st.session_state[f"customer_projects_communication_selected_draft_{project_id}"] = draft.id
                st.success("Manual draft saved.")
                st.rerun()
            except (CommunicationDraftServiceError, CommunicationDraftValidationError, RuntimeError, ValueError) as exc:
                st.warning(clean_ui_error(exc))


def render_existing_communication_draft_controls(
    communication_service: CommunicationDraftService,
    project_id: str,
    drafts,
    summary,
) -> None:
    labels = {f"{draft.title} ({draft.updated_at[:19]}, {draft.id[-6:]})": draft.id for draft in drafts}
    selected_id = st.selectbox(
        "Open communication draft",
        list(labels),
        key=f"customer_projects_communication_draft_selector_{project_id}",
    )
    draft = communication_service.get_draft(labels[selected_id])
    if draft is None:
        st.warning("Selected draft is no longer available.")
        return
    status_options = {label: value for value, label in COMMUNICATION_STATUS_LABELS.items()}
    language_options_map = language_labels()
    tone_options_map = tone_labels()
    with st.form(f"customer_projects_communication_edit_form_{draft.id}", clear_on_submit=False):
        title = st.text_input("Draft title", value=draft.title, key=f"customer_projects_communication_edit_title_{draft.id}")
        subject = st.text_input("Draft subject", value=draft.subject, key=f"customer_projects_communication_edit_subject_{draft.id}")
        body = st.text_area("Draft body", value=draft.body, height=260, key=f"customer_projects_communication_edit_body_{draft.id}")
        status_label = st.selectbox(
            "Draft status",
            list(status_options),
            index=list(status_options.values()).index(draft.status),
            key=f"customer_projects_communication_edit_status_{draft.id}",
        )
        language_label = st.selectbox(
            "Edit language",
            list(language_options_map),
            index=list(language_options_map.values()).index(draft.language),
            key=f"customer_projects_communication_edit_language_{draft.id}",
        )
        tone_label = st.selectbox(
            "Edit tone",
            list(tone_options_map),
            index=list(tone_options_map.values()).index(draft.tone),
            key=f"customer_projects_communication_edit_tone_{draft.id}",
        )
        saved = st.form_submit_button("Save Draft Changes", width="stretch", key=f"customer_projects_communication_save_button_{draft.id}")
    if saved:
        try:
            communication_service.update_draft(
                draft.id,
                title=title,
                subject=subject,
                body=body,
                language=language_options_map[language_label],
                tone=tone_options_map[tone_label],
                status=status_options[status_label],
            )
            st.success("Draft saved.")
            st.rerun()
        except (CommunicationDraftServiceError, CommunicationDraftValidationError, RuntimeError, ValueError) as exc:
            st.warning(clean_ui_error(exc))

    st.text_area(
        "Copy-ready plain text",
        value=f"Subject: {draft.subject}\n\n{draft.body}",
        height=180,
        key=f"customer_projects_communication_copy_ready_{draft.id}",
    )
    render_communication_evidence_panel(draft)
    render_communication_draft_actions(communication_service, draft, summary)


def render_communication_evidence_panel(draft) -> None:
    sources = draft_sources(draft)
    with st.expander("Evidence panel", expanded=draft.generation_mode != CommunicationGenerationMode.MANUAL):
        if not sources:
            st.info("No persisted source metadata is attached to this draft.")
            return
        st.dataframe(
            [
                {
                    "Citation": source.citation_marker,
                    "Source": source.source_title,
                    "Pages": source.pages,
                    "Section": source.section,
                    "Evidence status": source.evidence_status,
                    "Excerpt": source.excerpt,
                }
                for source in sources
            ],
            width="stretch",
            hide_index=True,
        )


def render_communication_draft_actions(communication_service: CommunicationDraftService, draft, summary) -> None:
    include_evidence = st.checkbox(
        "Include evidence appendix in draft exports",
        value=False,
        key=f"customer_projects_communication_export_include_evidence_{draft.id}",
    )
    txt_file = export_draft_txt(draft, summary.customer, summary.project, include_evidence=include_evidence)
    docx_file = export_draft_docx(draft, summary.customer, summary.project, include_evidence=include_evidence)
    col1, col2, col3, col4 = st.columns(4)
    col1.download_button(
        "Download Draft TXT",
        data=txt_file.content,
        file_name=txt_file.filename,
        mime=txt_file.mime_type,
        key=f"customer_projects_communication_download_txt_{draft.id}",
        width="stretch",
    )
    col2.download_button(
        "Download Draft DOCX",
        data=docx_file.content,
        file_name=docx_file.filename,
        mime=docx_file.mime_type,
        key=f"customer_projects_communication_download_docx_{draft.id}",
        width="stretch",
    )
    if col3.button("Duplicate Draft", key=f"customer_projects_communication_duplicate_button_{draft.id}"):
        communication_service.duplicate_draft(draft.id)
        st.success("Draft duplicated.")
        st.rerun()
    if col4.button("Archive Draft", key=f"customer_projects_communication_archive_button_{draft.id}"):
        communication_service.archive_draft(draft.id)
        st.success("Draft archived.")
        st.rerun()
    with st.expander("Delete communication draft", expanded=False):
        confirm = st.checkbox(
            "I understand this deletes only this draft and does not delete the project, chats, comparisons, sources, or documents.",
            key=f"customer_projects_communication_delete_confirm_{draft.id}",
        )
        if st.button("Delete Communication Draft", key=f"customer_projects_communication_delete_button_{draft.id}", disabled=not confirm):
            communication_service.delete_draft(draft.id)
            st.success("Draft deleted.")
            st.rerun()


def render_chat_workspace(
    rag_service: RAGService,
    chat_service: ChatService,
    index_service: IndexService,
    index_state_service: IndexStateService,
    settings: Settings,
    default_model: str,
) -> None:
    st.header("Chat Workspace")
    st.caption("Grounded chat with persistent local SQLite history. Answers are generated only through the existing RAG service and cited evidence.")
    initialize_chat_workspace_state(st.session_state)
    try:
        active_conversation = ensure_chat_workspace_conversation(chat_service)
    except RuntimeError as exc:
        st.error(clean_ui_error(exc))
        return

    index_status = index_state_service.get_index_status()
    render_index_status_indicator(index_status)
    vector_count = safe_vector_count(index_service)
    readiness = evaluate_chat_workspace_readiness(
        vector_count=vector_count,
        api_configured=settings.openai_api_configured,
        generation_model=default_model,
        embedding_model=settings.embedding_model,
        generation_provider=settings.generation_provider,
        embedding_provider=settings.embedding_provider,
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Indexed vectors", vector_count)
    col2.metric("Index state", "Stale" if index_status.stale else "Fresh")
    col3.metric("Generation model", default_model or "Not configured")

    if index_status.stale:
        st.warning("The vector index is marked stale. You can still ask questions, but sources may not reflect the latest document changes.")
    for message in readiness.messages:
        st.error(message)

    try:
        active_conversation = render_chat_conversation_controls(chat_service, active_conversation)
        st.session_state[CHAT_MESSAGES_KEY] = chat_service.load_conversation(active_conversation.id)
    except RuntimeError as exc:
        st.error(clean_ui_error(exc))
        return
    selected_template = render_chat_template_controls()

    messages = st.session_state[CHAT_MESSAGES_KEY]
    if not messages:
        st.info("Try asking a specific product, process, or troubleshooting question. The assistant will not answer without retrieved evidence.")

    for message in messages:
        render_chat_workspace_message(message)

    submitted_text = st.chat_input(
        "Ask a grounded question about your indexed documents",
        key="chat_workspace_input",
        disabled=not readiness.can_submit or bool(st.session_state[CHAT_IN_PROGRESS_KEY]),
        submit_mode="disable",
    )
    if submitted_text is None:
        return

    try:
        cleaned_question = normalize_chat_question(submitted_text)
    except ValueError as exc:
        st.warning(clean_ui_error(exc))
        return
    try:
        template_request = build_template_request_for_submission(selected_template, cleaned_question)
    except TemplateValidationError as exc:
        st.warning(clean_ui_error(exc))
        return

    try:
        chat_service.append_user_message_with_metadata(active_conversation.id, template_request.original_question, template_request.metadata())
    except RuntimeError as exc:
        st.error(clean_ui_error(exc))
        return
    with st.chat_message("user"):
        st.markdown(cleaned_question)

    st.session_state[CHAT_IN_PROGRESS_KEY] = True
    try:
        with st.chat_message("assistant"):
            with st.spinner("Retrieving evidence and generating a grounded answer..."):
                result = rag_service.run(RAGRequest(query=template_request.rag_query, model=default_model))
                display = build_chat_answer_display(result)
                display = attach_template_metadata(display, template_request.metadata())
            render_chat_answer(display)
        chat_service.append_assistant_message(active_conversation.id, template_request.original_question, display)
        st.session_state[CHAT_MESSAGES_KEY] = chat_service.load_conversation(active_conversation.id)
    except (RetrievalStageError, PromptBuildStageError, AnswerGenerationStageError) as exc:
        error_message = clean_ui_error(exc.__cause__ or exc)
        with st.chat_message("assistant"):
            st.error(error_message)
        persist_chat_error_safely(chat_service, active_conversation.id, template_request.original_question, error_message, template_request.metadata())
    except (RuntimeError, ValueError) as exc:
        error_message = clean_ui_error(exc)
        with st.chat_message("assistant"):
            st.error(error_message)
        persist_chat_error_safely(chat_service, active_conversation.id, template_request.original_question, error_message, template_request.metadata())
    finally:
        st.session_state[CHAT_IN_PROGRESS_KEY] = False


def render_product_comparison_workspace(
    comparison_service: ComparisonService,
    chat_service: ChatService,
    index_service: IndexService,
    index_state_service: IndexStateService,
    settings: Settings,
    default_model: str,
) -> None:
    st.header("Product Comparison")
    st.caption("Compare two to four adhesive products using only grounded knowledge-base evidence.")
    st.session_state.setdefault("product_comparison_in_progress", False)
    st.session_state.setdefault("product_comparison_last_result", None)
    st.session_state.setdefault("product_comparison_last_error", None)

    index_status = index_state_service.get_index_status()
    render_index_status_indicator(index_status)
    vector_count = safe_vector_count(index_service)
    readiness = evaluate_chat_workspace_readiness(
        vector_count=vector_count,
        api_configured=settings.openai_api_configured,
        generation_model=default_model,
        embedding_model=settings.embedding_model,
        generation_provider=settings.generation_provider,
        embedding_provider=settings.embedding_provider,
    )
    col1, col2, col3 = st.columns(3)
    col1.metric("Indexed vectors", vector_count)
    col2.metric("Index state", "Stale" if index_status.stale else "Fresh")
    col3.metric("Generation model", default_model or "Not configured")
    if index_status.stale:
        st.warning("The vector index is marked stale. Comparison is allowed, but sources may not reflect the latest document changes.")
    for message in readiness.messages:
        st.error(message)

    request = render_product_comparison_form()
    in_progress = bool(st.session_state["product_comparison_in_progress"])
    if st.button(
        "Compare Products",
        type="primary",
        width="stretch",
        key="product_comparison_compare_button",
        disabled=in_progress or not readiness.can_submit,
    ):
        st.session_state["product_comparison_in_progress"] = True
        st.session_state["product_comparison_last_error"] = None
        try:
            with st.spinner("Running grounded product comparison..."):
                result = comparison_service.run(request, model=default_model)
            st.session_state["product_comparison_last_result"] = result
        except (ComparisonValidationError, RetrievalStageError, PromptBuildStageError, AnswerGenerationStageError, RuntimeError, ValueError) as exc:
            st.session_state["product_comparison_last_result"] = None
            st.session_state["product_comparison_last_error"] = clean_ui_error(exc.__cause__ or exc)
        finally:
            st.session_state["product_comparison_in_progress"] = False

    error_message = st.session_state.get("product_comparison_last_error")
    if error_message:
        st.error(error_message)

    result = st.session_state.get("product_comparison_last_result")
    if isinstance(result, ComparisonResult):
        render_product_comparison_result(result, chat_service)
    render_saved_comparison_exports(chat_service)


def render_product_comparison_form() -> ComparisonRequest:
    st.subheader("Comparison inputs")
    product_columns = st.columns(2)
    product_values = (
        product_columns[0].text_input("Product 1", key="product_comparison_product_1"),
        product_columns[1].text_input("Product 2", key="product_comparison_product_2"),
        product_columns[0].text_input("Product 3", key="product_comparison_product_3"),
        product_columns[1].text_input("Product 4", key="product_comparison_product_4"),
    )
    criteria = criteria_catalog()
    criteria_labels = {criterion.display_name: criterion.id for criterion in criteria}
    default_labels = [criterion.display_name for criterion in criteria if criterion.id in DEFAULT_CRITERIA_IDS]
    selected_labels = st.multiselect(
        "Comparison criteria",
        list(criteria_labels),
        default=default_labels,
        key="product_comparison_selected_criteria",
    )
    with st.expander("Application context and constraints", expanded=True):
        context = ComparisonContext(
            application_context=st.text_area("Application context", height=80, key="product_comparison_application_context"),
            substrates_materials=st.text_area("Substrates/materials", height=80, key="product_comparison_substrates_materials"),
            service_temperature=st.text_input("Service temperature", key="product_comparison_service_temperature"),
            cure_constraints=st.text_area("Cure constraints", height=80, key="product_comparison_cure_constraints"),
            process_constraints=st.text_area("Process constraints", height=80, key="product_comparison_process_constraints"),
            environmental_exposure=st.text_area("Environmental exposure", height=80, key="product_comparison_environmental_exposure"),
            customer_priorities=st.text_area("Customer priorities", height=80, key="product_comparison_customer_priorities"),
            additional_notes=st.text_area("Additional notes", height=80, key="product_comparison_additional_notes"),
        )
    return ComparisonRequest(
        products=tuple(product_values),
        selected_criteria=tuple(criteria_labels[label] for label in selected_labels),
        context=context,
    )


def render_product_comparison_result(result: ComparisonResult, chat_service: ChatService) -> None:
    st.subheader("Comparison table")
    if result.parse_message:
        st.info(result.parse_message)
    st.dataframe(comparison_table_rows(result), width="stretch", hide_index=True)

    st.subheader("Recommendation")
    status_label = STATUS_LABELS[result.recommendation.evidence_status]
    st.markdown(f"**Evidence status:** {status_label}")
    if result.recommendation.best_fit_product:
        st.markdown(f"**Best-fit product:** {result.recommendation.best_fit_product}")
    st.markdown(result.recommendation.summary)
    if result.recommendation.limitations:
        st.markdown(f"**Limitations:** {result.recommendation.limitations}")
    if result.recommendation.missing_information:
        st.markdown(f"**Missing information:** {result.recommendation.missing_information}")

    render_product_comparison_details(result)
    with st.expander("Raw grounded answer", expanded=not result.structured):
        st.markdown(result.raw_answer)
    render_chat_answer(result.answer_display)
    render_comparison_export_controls(
        ComparisonExportService().from_result(result),
        key_prefix="product_comparison_current",
    )
    render_save_comparison_to_chat(result, chat_service)


def render_product_comparison_details(result: ComparisonResult) -> None:
    st.subheader("Criterion evidence details")
    for criterion in result.criteria_results:
        with st.expander(criterion.criterion_name, expanded=False):
            for value in criterion.product_values:
                st.markdown(f"**{value.product_name}**")
                st.markdown(f"Value: {value.display_value}")
                st.markdown(f"Evidence status: {STATUS_LABELS[value.evidence_status]}")
                if value.citation_references:
                    st.markdown(f"Citations: {', '.join(value.citation_references)}")
                if value.evidence_excerpt:
                    st.markdown(truncate_excerpt(value.evidence_excerpt, 300))
                if value.notes:
                    st.caption(value.notes)
                st.divider()


def render_save_comparison_to_chat(result: ComparisonResult, chat_service: ChatService) -> None:
    st.subheader("Save to conversation")
    conversations = chat_service.list_conversations()
    conversation_options = {f"{conversation.title} ({conversation.updated_at[:19]}, {conversation.id[-6:]})": conversation.id for conversation in conversations}
    save_mode = st.selectbox(
        "Save target",
        ["New conversation", "Existing conversation"],
        key="product_comparison_save_mode",
    )
    selected_conversation_id = None
    if save_mode == "Existing conversation" and conversation_options:
        selected_label = st.selectbox(
            "Conversation",
            list(conversation_options),
            key="product_comparison_save_conversation_selector",
        )
        selected_conversation_id = conversation_options[selected_label]
    if st.button("Save Comparison to Conversation", key="product_comparison_save_button"):
        try:
            conversation = (
                chat_service.ensure_active_conversation(selected_conversation_id)
                if selected_conversation_id
                else chat_service.create_new_conversation()
            )
            title = f"Product comparison: {', '.join(result.request.products)}"
            chat_service.rename_conversation(conversation.id, title)
            summary = comparison_request_summary(result.request)
            metadata = result.answer_display.template_metadata | {"comparison": result.metadata()}
            answer_display = replace(result.answer_display, template_metadata=metadata)
            chat_service.append_user_message_with_metadata(conversation.id, summary, metadata)
            chat_service.append_assistant_message(conversation.id, summary, answer_display)
            st.success("Comparison saved to conversation.")
        except (ChatValidationError, ChatServiceError, RuntimeError) as exc:
            st.error(clean_ui_error(exc))


def render_comparison_export_controls(comparison: ExportableComparison, key_prefix: str) -> None:
    st.subheader("Export Comparison")
    export_service = ComparisonExportService()
    try:
        files = {
            ExportFormat.DOCX: export_service.export(comparison, ExportFormat.DOCX),
            ExportFormat.PDF: export_service.export(comparison, ExportFormat.PDF),
            ExportFormat.CSV: export_service.export(comparison, ExportFormat.CSV),
        }
    except ExportValidationError as exc:
        st.warning(clean_ui_error(exc))
        return
    col1, col2, col3 = st.columns(3)
    col1.download_button(
        "Download DOCX",
        data=files[ExportFormat.DOCX].content,
        file_name=files[ExportFormat.DOCX].filename,
        mime=files[ExportFormat.DOCX].mime_type,
        key=f"{key_prefix}_download_docx",
        width="stretch",
    )
    col2.download_button(
        "Download PDF",
        data=files[ExportFormat.PDF].content,
        file_name=files[ExportFormat.PDF].filename,
        mime=files[ExportFormat.PDF].mime_type,
        key=f"{key_prefix}_download_pdf",
        width="stretch",
    )
    col3.download_button(
        "Download CSV",
        data=files[ExportFormat.CSV].content,
        file_name=files[ExportFormat.CSV].filename,
        mime=files[ExportFormat.CSV].mime_type,
        key=f"{key_prefix}_download_csv",
        width="stretch",
    )


def render_saved_comparison_exports(chat_service: ChatService) -> None:
    st.subheader("Export saved comparison")
    try:
        saved = list_saved_comparison_messages(chat_service)
    except (ChatServiceError, RuntimeError) as exc:
        st.warning(clean_ui_error(exc))
        return
    if not saved:
        st.caption("No saved product comparisons were found in chat history.")
        return
    options = {
        f"{conversation.title} - {message.timestamp[:19]} ({message.metadata.get('message_id', '')[-6:]})": message
        for conversation, message in saved
    }
    selected_label = st.selectbox(
        "Saved comparison",
        list(options),
        key="product_comparison_saved_export_selector",
    )
    selected_message = options[selected_label]
    try:
        comparison = ComparisonExportService().from_chat_message(selected_message)
    except ExportValidationError as exc:
        st.warning(clean_ui_error(exc))
        return
    render_comparison_export_controls(
        comparison,
        key_prefix=f"product_comparison_saved_{selected_message.metadata.get('message_id', 'unknown')}",
    )


def list_saved_comparison_messages(chat_service: ChatService) -> list[tuple[ChatConversation, ChatWorkspaceMessage]]:
    saved: list[tuple[ChatConversation, ChatWorkspaceMessage]] = []
    for conversation in chat_service.list_conversations():
        pending_comparison_metadata: dict[str, object] | None = None
        for message in chat_service.load_conversation(conversation.id):
            template_metadata = message.metadata.get("template")
            if isinstance(template_metadata, dict) and isinstance(template_metadata.get("comparison"), dict):
                pending_comparison_metadata = template_metadata["comparison"]
            if not message.answer:
                continue
            metadata = message.answer.template_metadata
            comparison_metadata = metadata.get("comparison") if isinstance(metadata, dict) else None
            if not isinstance(comparison_metadata, dict) and pending_comparison_metadata and metadata.get("display_mode") == "product_comparison_workspace":
                answer = replace(message.answer, template_metadata=metadata | {"comparison": pending_comparison_metadata})
                message = replace(message, answer=answer)
                comparison_metadata = pending_comparison_metadata
            if isinstance(comparison_metadata, dict):
                saved.append((conversation, message))
                pending_comparison_metadata = None
    return saved


def comparison_request_summary(request: ComparisonRequest) -> str:
    return (
        f"Product comparison request\n"
        f"Products: {', '.join(request.products)}\n"
        f"Criteria: {', '.join(request.selected_criteria)}"
    )


def persist_chat_error_safely(
    chat_service: ChatService,
    conversation_id: str,
    question: str,
    error_message: str,
    template_metadata: dict[str, object] | None = None,
) -> None:
    try:
        chat_service.append_error_message(conversation_id, question, error_message, template_metadata)
        st.session_state[CHAT_MESSAGES_KEY] = chat_service.load_conversation(conversation_id)
    except RuntimeError as exc:
        st.error(clean_ui_error(exc))


def render_chat_template_controls() -> AnswerTemplate:
    catalog = template_catalog()
    labels = {template.display_name: template.id for template in catalog}
    selected_label = st.selectbox(
        "Answer template",
        list(labels),
        index=0,
        key="chat_workspace_template_selector",
    )
    selected_template = get_template(labels[selected_label])
    st.caption(selected_template.description)
    with st.expander("Template details and optional context", expanded=selected_template.id != DEFAULT_TEMPLATE_ID):
        st.markdown("**Expected output sections**")
        st.markdown("\n".join(f"- {section}" for section in selected_template.output_sections))
        if selected_template.fields:
            st.markdown("**Template context**")
            for field in selected_template.fields:
                label = f"{field.label}{' *' if field.required else ''}"
                st.text_area(
                    label,
                    placeholder=field.placeholder,
                    height=80,
                    key=f"chat_workspace_template_field_{selected_template.id}_{field.id}",
                )
        else:
            st.info("This template uses only the chat question.")
    return selected_template


def build_template_request_for_submission(template: AnswerTemplate, question: str) -> TemplateBuildResult:
    values = {
        field.id: str(st.session_state.get(f"chat_workspace_template_field_{template.id}_{field.id}", ""))
        for field in template.fields
    }
    return TemplateRequestBuilder().build(template_id=template.id, question=question, field_values=values)


def attach_template_metadata(answer: ChatAnswerDisplay, template_metadata: dict[str, object]) -> ChatAnswerDisplay:
    return ChatAnswerDisplay(
        answer_text=answer.answer_text,
        cited_evidence_ids=answer.cited_evidence_ids,
        unsupported_citation_ids=answer.unsupported_citation_ids,
        insufficient_evidence=answer.insufficient_evidence,
        model=answer.model,
        finish_reason=answer.finish_reason,
        sources=answer.sources,
        retrieval_result_count=answer.retrieval_result_count,
        included_evidence_count=answer.included_evidence_count,
        context_character_count=answer.context_character_count,
        template_metadata=template_metadata,
    )


def ensure_chat_workspace_conversation(chat_service: ChatService) -> ChatConversation:
    active_id = st.session_state.get(CHAT_ACTIVE_CONVERSATION_ID_KEY)
    conversation = chat_service.ensure_active_conversation(str(active_id) if active_id else None)
    st.session_state[CHAT_ACTIVE_CONVERSATION_ID_KEY] = conversation.id
    return conversation


def render_chat_conversation_controls(chat_service: ChatService, active_conversation: ChatConversation) -> ChatConversation:
    st.subheader("Conversation History")
    col1, col2 = st.columns([1, 2])
    if col1.button("New Conversation", key="chat_workspace_new_conversation_button", disabled=bool(st.session_state[CHAT_IN_PROGRESS_KEY])):
        conversation = chat_service.create_new_conversation()
        st.session_state[CHAT_ACTIVE_CONVERSATION_ID_KEY] = conversation.id
        st.session_state[CHAT_MESSAGES_KEY] = []
        st.rerun()

    conversations = chat_service.list_conversations()
    conversation_options = {
        f"{conversation.title} ({conversation.updated_at[:19]}, {conversation.id[-6:]})": conversation.id
        for conversation in conversations
    }
    labels = list(conversation_options)
    active_label = next(
        (label for label, conversation_id in conversation_options.items() if conversation_id == active_conversation.id),
        labels[0] if labels else "",
    )
    selected_label = col2.selectbox(
        "Select conversation",
        labels,
        index=labels.index(active_label) if active_label in labels else 0,
        key="chat_workspace_conversation_selector",
    )
    selected_id = conversation_options.get(selected_label)
    if selected_id and selected_id != active_conversation.id:
        active_conversation = chat_service.ensure_active_conversation(selected_id)
        st.session_state[CHAT_ACTIVE_CONVERSATION_ID_KEY] = active_conversation.id
        st.session_state[CHAT_MESSAGES_KEY] = chat_service.load_conversation(active_conversation.id)

    rename_col, clear_col = st.columns(2)
    new_title = rename_col.text_input(
        "Rename selected conversation",
        value=active_conversation.title,
        key=f"chat_workspace_rename_title_{active_conversation.id}",
    )
    if rename_col.button("Rename Conversation", key=f"chat_workspace_rename_button_{active_conversation.id}"):
        try:
            active_conversation = chat_service.rename_conversation(active_conversation.id, new_title)
            st.session_state[CHAT_ACTIVE_CONVERSATION_ID_KEY] = active_conversation.id
            st.rerun()
        except (ChatValidationError, ChatServiceError, RuntimeError) as exc:
            st.error(clean_ui_error(exc))

    if clear_col.button(
        "Clear Messages for Current Conversation",
        key=f"chat_workspace_clear_messages_button_{active_conversation.id}",
        disabled=bool(st.session_state[CHAT_IN_PROGRESS_KEY]),
    ):
        chat_service.clear_messages(active_conversation.id)
        st.session_state[CHAT_MESSAGES_KEY] = []
        st.rerun()

    with st.expander("Delete selected conversation", expanded=False):
        st.warning(f"Delete conversation: {active_conversation.title}")
        confirm_delete = st.checkbox(
            "I understand this deletes only this conversation and its messages.",
            key=f"chat_workspace_delete_confirm_{active_conversation.id}",
        )
        if st.button(
            "Delete Conversation",
            key=f"chat_workspace_delete_button_{active_conversation.id}",
            disabled=not confirm_delete or bool(st.session_state[CHAT_IN_PROGRESS_KEY]),
        ):
            try:
                replacement = chat_service.delete_conversation(active_conversation.id)
                st.session_state[CHAT_ACTIVE_CONVERSATION_ID_KEY] = replacement.id
                st.session_state[CHAT_MESSAGES_KEY] = chat_service.load_conversation(replacement.id)
                st.rerun()
            except (ChatServiceError, RuntimeError) as exc:
                st.error(clean_ui_error(exc))

    return active_conversation


def safe_vector_count(index_service: IndexService) -> int:
    try:
        return index_service.count()
    except RuntimeError:
        return 0


def render_chat_workspace_message(message: ChatWorkspaceMessage) -> None:
    with st.chat_message(message.role):
        if message.role == "user":
            st.markdown(message.content)
        elif message.error:
            st.error(message.error.message)
        elif message.answer:
            render_chat_answer(message.answer)
        else:
            st.markdown(message.content)


def render_chat_answer(answer: ChatAnswerDisplay) -> None:
    if answer.insufficient_evidence:
        st.warning("Evidence is insufficient for part or all of this answer.")
    if answer.unsupported_citation_ids:
        st.warning(f"Unsupported citation IDs: {', '.join(answer.unsupported_citation_ids)}")
    if answer.template_metadata:
        st.caption(f"Template: {answer.template_metadata.get('template_name', 'Unknown template')}")
    rendered_sections = parse_template_sections(answer.answer_text, expected_sections_from_metadata(answer.template_metadata))
    found_sections = [section for section in rendered_sections if section.found]
    if found_sections:
        for section in found_sections:
            st.markdown(f"**{section.title}**")
            st.markdown(section.content)
        missing = [section.title for section in rendered_sections if not section.found]
        if missing:
            st.caption(f"Template sections not found in model output: {', '.join(missing)}")
    else:
        st.markdown(answer.answer_text)

    meta1, meta2, meta3 = st.columns(3)
    meta1.metric("Sources", len(answer.sources))
    meta2.metric("Retrieved chunks", answer.retrieval_result_count)
    meta3.metric("Context characters", answer.context_character_count)
    st.caption(f"Model: {answer.model}; finish reason: {answer.finish_reason or 'N/A'}")

    if not answer.sources:
        st.info("No cited sources were returned for this answer.")
        return

    with st.expander("Sources", expanded=True):
        for source in answer.sources:
            render_chat_source(source)


def render_chat_source(source: ChatSourceSummary) -> None:
    title = f"[{source.evidence_id}] {source.source_name}"
    if source.pages:
        title = f"{title}, pages {source.pages}"
    st.markdown(f"**{title}**")
    source_details = (
        f"Section: {source.section_title or 'N/A'} | "
        f"Document ID: {source.document_id} | "
        f"Section ID: {source.section_id} | "
        f"Chunk: {source.chunk_id}"
    )
    if source.final_score is not None:
        source_details = f"{source_details} | Score: {source.final_score:.4f}"
    st.caption(source_details)
    if source.category:
        st.caption(f"Category: {source.category}")
    st.markdown(source.excerpt)
    st.divider()


def render_rag_debug(rag_service: RAGService, default_model: str) -> None:
    st.header("RAG Debug")
    st.caption("Runs one grounded RAG request. No chat history, agents, tools, web search, retries, or streaming are used.")

    with st.form("rag_debug_form", clear_on_submit=False):
        question = st.text_area("Question", height=120, key="rag_debug_question")
        col1, col2, col3, col4 = st.columns(4)
        top_k = col1.number_input("Top K", min_value=1, max_value=20, value=5, step=1, key="rag_debug_top_k")
        fetch_k = col2.number_input("Fetch K", min_value=1, max_value=100, value=20, step=1, key="rag_debug_fetch_k")
        minimum_similarity = col3.slider(
            "Minimum Similarity",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05,
            key="rag_debug_minimum_similarity",
        )
        title_weight = col4.slider(
            "Title Weight",
            min_value=0.0,
            max_value=0.3,
            value=DEFAULT_TITLE_WEIGHT,
            step=0.01,
            key="rag_debug_title_weight",
        )
        col5, col6 = st.columns(2)
        max_evidence_items = col5.number_input(
            "Maximum Evidence Items",
            min_value=1,
            max_value=20,
            value=5,
            step=1,
            key="rag_debug_max_evidence_items",
        )
        max_context_characters = col6.number_input(
            "Maximum Context Characters",
            min_value=1,
            max_value=50000,
            value=12000,
            step=500,
            key="rag_debug_max_context_characters",
        )
        col7, col8, col9 = st.columns(3)
        generation_model = col7.text_input("Generation Model", value=default_model, key="rag_debug_generation_model")
        temperature = col8.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=0.1,
            step=0.05,
            key="rag_debug_temperature",
        )
        max_output_tokens = col9.number_input(
            "Maximum Output Tokens",
            min_value=1,
            max_value=8000,
            value=1200,
            step=100,
            key="rag_debug_max_output_tokens",
        )
        validate_citations = st.checkbox("Validate Citations", value=True, key="rag_debug_validate_citations")
        submitted = st.form_submit_button(
            "Run Grounded RAG",
            type="primary",
            width="stretch",
            key="rag_debug_run_button",
        )

    if submitted:
        cleaned_question = question.strip()
        st.session_state["rag_debug_last_result"] = None
        try:
            if not cleaned_question:
                raise ValueError("Enter a question before running grounded RAG.")
            if int(fetch_k) < int(top_k):
                raise ValueError("Fetch K must be greater than or equal to Top K.")
            request = RAGRequest(
                query=cleaned_question,
                top_k=int(top_k),
                fetch_k=int(fetch_k),
                minimum_similarity=float(minimum_similarity),
                title_weight=float(title_weight),
                max_evidence_items=int(max_evidence_items),
                max_context_characters=int(max_context_characters),
                model=generation_model.strip() or default_model,
                temperature=float(temperature),
                max_output_tokens=int(max_output_tokens),
                validate_citations=validate_citations,
            )
            st.session_state["rag_debug_last_request"] = request
            with st.spinner("Running grounded RAG..."):
                result = rag_service.run(request)
        except ValueError as exc:
            st.session_state["rag_debug_last_request"] = None
            st.session_state["rag_debug_last_error"] = clean_ui_error(exc)
        except RetrievalStageError as exc:
            st.session_state["rag_debug_last_error"] = f"Retrieval stage failed: {clean_ui_error(exc.__cause__ or exc)}"
        except PromptBuildStageError as exc:
            st.session_state["rag_debug_last_error"] = f"Prompt build stage failed: {clean_ui_error(exc.__cause__ or exc)}"
        except AnswerGenerationStageError as exc:
            st.session_state["rag_debug_last_error"] = f"Answer generation stage failed: {clean_ui_error(exc.__cause__ or exc)}"
        except RuntimeError as exc:
            st.session_state["rag_debug_last_error"] = clean_ui_error(exc)
        else:
            st.session_state["rag_debug_last_result"] = result
            st.session_state["rag_debug_last_error"] = None

    error_message = st.session_state.get("rag_debug_last_error")
    if error_message:
        st.error(error_message)

    result = st.session_state.get("rag_debug_last_result")
    if result:
        render_rag_debug_result(result)


def render_rag_debug_result(result: RAGResult) -> None:
    st.subheader("Grounded Answer")
    if result.answer.insufficient_evidence:
        st.warning("The answer is marked as insufficient evidence.")
    if result.answer.unsupported_citation_ids:
        st.warning(f"Unsupported citations: {', '.join(result.answer.unsupported_citation_ids)}")
    st.markdown(result.answer.answer_text)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Model", result.answer.model)
    col2.metric("Finish Reason", result.answer.finish_reason or "N/A")
    col3.metric("Cited Evidence", len(result.answer.cited_evidence_ids))
    col4.metric("Unsupported Citations", len(result.answer.unsupported_citation_ids))
    usage = result.answer.usage
    if usage:
        token1, token2, token3 = st.columns(3)
        token1.metric("Input Tokens", usage.input_tokens if usage.input_tokens is not None else "N/A")
        token2.metric("Output Tokens", usage.output_tokens if usage.output_tokens is not None else "N/A")
        token3.metric("Total Tokens", usage.total_tokens if usage.total_tokens is not None else "N/A")
    st.caption(f"Cited evidence IDs: {', '.join(result.answer.cited_evidence_ids) or 'None'}")

    render_rag_evidence(result)
    render_rag_diagnostics(result)
    render_rag_retrieval_results(result)
    render_rag_excluded_evidence(result)
    render_rag_prompt_inspection(result)


def render_rag_evidence(result: RAGResult) -> None:
    st.subheader("Citation Evidence")
    cited = set(result.answer.cited_evidence_ids)
    if not result.prompt.included_evidence:
        st.info("No included evidence.")
        return
    for evidence in result.prompt.included_evidence:
        state = "cited" if evidence.evidence_id in cited else "available, uncited"
        with st.expander(f"[{evidence.evidence_id}] {evidence.section_title or evidence.chunk_id} - {state}", expanded=evidence.evidence_id in cited):
            st.caption(state.title())
            col1, col2 = st.columns(2)
            col1.markdown(f"**Source:** {evidence.source_name or 'Unknown source'}")
            col2.markdown(f"**Final score:** {evidence.final_score:.4f}" if evidence.final_score is not None else "**Final score:** N/A")
            st.markdown(f"**Document ID:** `{evidence.document_id}`")
            st.markdown(f"**Section ID:** `{evidence.section_id}`")
            st.markdown(f"**Chunk ID:** `{evidence.chunk_id}`")
            st.markdown("**Included Content**")
            st.markdown(evidence.content)


def render_rag_diagnostics(result: RAGResult) -> None:
    st.subheader("RAG Diagnostics")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Retrieved", result.diagnostics.retrieval_result_count)
    col2.metric("Included Evidence", result.diagnostics.included_evidence_count)
    col3.metric("Excluded Evidence", result.diagnostics.excluded_evidence_count)
    col4.metric("Context Characters", result.diagnostics.context_character_count)
    col5, col6, col7 = st.columns(3)
    col5.metric("Cited Evidence", result.diagnostics.cited_evidence_count)
    col6.metric("Unsupported Citations", result.diagnostics.unsupported_citation_count)
    col7.metric("Insufficient Evidence", "Yes" if result.diagnostics.insufficient_evidence else "No")


def render_rag_retrieval_results(result: RAGResult) -> None:
    with st.expander("Retrieval Results", expanded=False):
        chunks = [chunk for retrieval_result in result.retrieval_results for chunk in retrieval_result.chunks]
        if not chunks:
            st.info("No retrieval results.")
            return
        st.dataframe(
            [
                {
                    "Rank": chunk.rank,
                    "Section": chunk.section_title,
                    "Source": chunk_source_name(chunk),
                    "Final Score": round(chunk.final_score if chunk.final_score is not None else chunk.similarity_score, 4),
                    "Vector Score": round(chunk.vector_score if chunk.vector_score is not None else chunk.similarity_score, 4),
                    "Title Score": round(chunk.title_score, 4),
                    "Chunk Excerpt": excerpt_text(chunk.text),
                }
                for chunk in sorted(chunks, key=lambda item: item.rank)
            ],
            width="stretch",
            hide_index=True,
        )


def render_rag_excluded_evidence(result: RAGResult) -> None:
    if not result.prompt.excluded_evidence:
        return
    with st.expander("Excluded Evidence", expanded=False):
        st.dataframe(
            [
                {
                    "Evidence": excluded.evidence.evidence_id or excluded.evidence.chunk_id,
                    "Section": excluded.evidence.section_title,
                    "Reason": excluded.reason,
                }
                for excluded in result.prompt.excluded_evidence
            ],
            width="stretch",
            hide_index=True,
        )


def render_rag_prompt_inspection(result: RAGResult) -> None:
    with st.expander("Prompt Inspection", expanded=False):
        st.markdown("**System Prompt**")
        st.code(result.prompt.system_prompt, language="text")
        st.markdown("**User Prompt**")
        st.code(result.prompt.user_prompt, language="text")


def chunk_source_name(chunk: RetrievedChunk) -> str:
    return str(chunk.metadata.get("source_name") or chunk.metadata.get("file_name") or chunk.document_title or "")


def excerpt_text(text: str, limit: int = 240) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= limit:
        return cleaned
    return f"{cleaned[: limit - 3].rstrip()}..."


def render_retrieval_evaluation(retriever: Retriever) -> None:
    st.header("Retrieval Evaluation")
    st.caption("Measures whether retrieval returns expected evidence sections. No answer generation is performed.")
    dataset_path = DEFAULT_DATASET_PATH
    st.markdown(f"**Dataset:** `{dataset_path}`")
    try:
        cases = load_evaluation_cases(dataset_path)
    except (RuntimeError, ValueError) as exc:
        st.error(f"Unable to load evaluation dataset: {clean_ui_error(exc)}")
        return

    st.metric("Evaluation Cases", len(cases))
    col1, col2, col3, col4 = st.columns(4)
    top_k = col1.number_input("Evaluation Top K", min_value=1, max_value=20, value=5, step=1, key="evaluation_top_k")
    fetch_k = col2.number_input("Evaluation Fetch K", min_value=1, max_value=100, value=20, step=1, key="evaluation_fetch_k")
    minimum_similarity = col3.slider(
        "Evaluation Minimum Similarity",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.05,
        key="evaluation_minimum_similarity",
    )
    title_weight = col4.slider(
        "Evaluation Title Weight",
        min_value=0.0,
        max_value=0.3,
        value=DEFAULT_TITLE_WEIGHT,
        step=0.01,
        key="evaluation_title_weight",
    )

    if st.button("Run Evaluation", type="primary", width="stretch", key="evaluation_run_button"):
        evaluator = RetrievalEvaluator(retriever)
        progress = st.progress(0, text="Running retrieval evaluation...")
        results: list[RetrievalEvaluationResult] = []
        for index, case in enumerate(cases, start=1):
            results.append(
                evaluator.evaluate_case(
                    case,
                    top_k=int(top_k),
                    fetch_k=int(fetch_k),
                    minimum_similarity=float(minimum_similarity),
                    title_weight=float(title_weight),
                )
            )
            progress.progress(index / len(cases), text=f"Evaluated {index} of {len(cases)} cases")
        summary = summarize_results(
            tuple(results),
            top_k=int(top_k),
            fetch_k=int(fetch_k),
            minimum_similarity=float(minimum_similarity),
            title_weight=float(title_weight),
        )
        try:
            report_paths = save_evaluation_reports(summary, DEFAULT_RESULTS_DIR)
        except OSError as exc:
            st.session_state["evaluation_last_error"] = f"Evaluation completed, but report export failed: {clean_ui_error(exc)}"
        else:
            st.session_state["evaluation_last_report_paths"] = tuple(str(path) for path in report_paths)
            st.session_state["evaluation_last_error"] = None
        st.session_state["evaluation_last_summary"] = summary
        progress.empty()

    error_message = st.session_state.get("evaluation_last_error")
    if error_message:
        st.error(error_message)

    summary = st.session_state.get("evaluation_last_summary")
    if not summary:
        return

    render_evaluation_summary(summary)
    render_evaluation_results(summary)


def render_evaluation_summary(summary: RetrievalEvaluationSummary) -> None:
    st.subheader("Evaluation Summary")
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    col1.metric("Cases", summary.total_cases)
    col2.metric("Top-1", f"{summary.top1_accuracy:.2%}")
    col3.metric("Top-3", f"{summary.top3_accuracy:.2%}")
    col4.metric("Top-5", f"{summary.top5_recall:.2%}")
    col5.metric("MRR", f"{summary.mean_reciprocal_rank:.3f}")
    col6.metric("Errors", summary.error_cases)
    report_paths = st.session_state.get("evaluation_last_report_paths")
    if report_paths:
        st.caption(f"Reports: {report_paths[0]} and {report_paths[1]}")


def render_evaluation_results(summary: RetrievalEvaluationSummary) -> None:
    st.subheader("Evaluation Results")
    filter_choice = st.selectbox(
        "Filter results",
        ["All", "Top-1 misses", "Top-3 misses", "Top-5 misses", "Errors"],
        key="evaluation_result_filter",
    )
    filtered_results = filter_evaluation_results(summary.results, filter_choice)
    st.dataframe(
        [
            {
                "Case": result.case_id,
                "Status": result.status.value,
                "Expected Rank": result.expected_rank or "",
                "Top-1": result.top1_hit,
                "Top-3": result.top3_hit,
                "Top-5": result.top5_hit,
                "Reciprocal Rank": round(result.reciprocal_rank, 4),
                "Query": result.query,
            }
            for result in filtered_results
        ],
        width="stretch",
        hide_index=True,
    )
    for result in filtered_results:
        title = f"{result.case_id} - {result.status.value}"
        with st.expander(title, expanded=result.status != RetrievalEvaluationStatus.MATCHED):
            st.markdown(f"**Query:** {result.query}")
            st.markdown(f"**Expected sections:** {' | '.join(result.expected_section_titles)}")
            st.markdown(f"**Expected rank:** {result.expected_rank or 'Not found'}")
            if result.error_message:
                st.error(result.error_message)
            st.dataframe(
                [
                    {
                        "Rank": index,
                        "Section": title,
                        "Final Score": round(result.returned_final_scores[index - 1], 4) if index <= len(result.returned_final_scores) else "",
                        "Vector Score": round(result.returned_vector_scores[index - 1], 4) if index <= len(result.returned_vector_scores) else "",
                        "Title Score": round(result.returned_title_scores[index - 1], 4) if index <= len(result.returned_title_scores) else "",
                    }
                    for index, title in enumerate(result.returned_section_titles, start=1)
                ],
                width="stretch",
                hide_index=True,
            )


def filter_evaluation_results(
    results: tuple[RetrievalEvaluationResult, ...],
    filter_choice: str,
) -> tuple[RetrievalEvaluationResult, ...]:
    if filter_choice == "Top-1 misses":
        return tuple(result for result in results if not result.top1_hit)
    if filter_choice == "Top-3 misses":
        return tuple(result for result in results if not result.top3_hit)
    if filter_choice == "Top-5 misses":
        return tuple(result for result in results if not result.top5_hit)
    if filter_choice == "Errors":
        return tuple(result for result in results if result.status == RetrievalEvaluationStatus.ERROR)
    return results


def main() -> None:
    settings = get_settings()
    directory_status = initialize_data_directories(settings)
    database_path = get_database_path(settings.database_dir)
    document_service = DocumentService(database_path=database_path, documents_dir=settings.documents_dir)
    structure_service = StructureService(database_path=database_path)
    chunk_service = ChunkService(database_path=database_path)
    embedding_service = EmbeddingService(database_path=database_path)
    index_state_service = IndexStateService(database_path)
    vector_index_config = get_vector_index_config()
    embedding_dimension = embedding_service.provider.dimension() or latest_embedding_dimension(
        database_path,
        embedding_service.provider.provider_name(),
        embedding_service.provider.model_name(),
    )
    embedding_profile = EmbeddingProfile(
        provider=embedding_service.provider.provider_name(),
        model=embedding_service.provider.model_name(),
        dimension=embedding_dimension,
    )
    active_collection_provider = ActiveCollectionProvider(database_path)
    vector_store = ChromaVectorStore(settings.chroma_dir, embedding_profile, vector_index_config, active_collection_provider)
    vector_store.initialize_active_collection_state()
    index_service = IndexService(
        database_path=database_path,
        vector_store=vector_store,
        profile=embedding_profile,
        config=vector_index_config,
    )
    rebuild_service = IndexRebuildService(
        document_service=document_service,
        structure_service=structure_service,
        chunk_service=chunk_service,
        embedding_service=embedding_service,
        index_service=index_service,
        index_state_service=index_state_service,
        active_collection_provider=active_collection_provider,
    )
    chat_service = ChatService(ChatRepository(database_path))
    customer_project_service = CustomerProjectService(CustomerRepository(database_path), chat_service)
    customer_project_export_service = CustomerProjectExportService(customer_project_service, chat_service)
    retriever = Retriever(
        database_path=database_path,
        embedding_provider=embedding_service.provider,
        vector_store=vector_store,
        profile=embedding_profile,
        config=vector_index_config,
    )
    rag_service = RAGService(retriever=retriever)
    communication_request_builder = CommunicationRequestBuilder(customer_project_service, chat_service)
    communication_draft_service = CommunicationDraftService(
        CommunicationDraftRepository(database_path),
        communication_request_builder,
        rag_service,
    )
    comparison_service = ComparisonService(rag_service)
    document_service.initialize()
    structure_service.initialize()
    chunk_service.initialize()
    embedding_service.initialize()
    chat_service.initialize()
    customer_project_service.initialize()
    communication_draft_service.initialize()

    st.title("胶粘剂工程师智能体")
    st.subheader("当前阶段：本地文档管理与 PDF 解析元数据")

    st.write("本地数据目录状态")
    st.table(
        [
            {"目录": name, "路径": str(path.relative_to(settings.project_root)), "状态": "可用" if directory_status[name] else "不可用"}
            for name, path in settings.required_data_directories().items()
        ]
    )

    st.write("AI Provider 状态")
    st.table(
        [
            {"Setting": name, "Value": value}
            for name, value in settings.ai_provider_configuration_status().items()
        ]
    )
    st.write("当前功能说明")
    st.write("本阶段支持本地 SQLite 文档库、显式同步、分类、可编辑备注、解析元数据保存和单页文本预览。")
    st.warning("OCR、文档切分、知识检索、向量索引、OpenAI 调用、聊天和配方优化尚未实现。")

    page = st.sidebar.radio(
        "Navigation",
        [
            "Document Library",
            "Vector Index",
            "Retrieval Debug",
            "Retrieval Evaluation",
            "Chat Workspace",
            "Product Comparison",
            "Customer Projects",
            "RAG Debug",
        ],
        key="app_navigation",
    )
    if page == "Document Library":
        upload_service = DocumentUploadService(settings.documents_dir, settings.max_upload_size_mb)
        lifecycle_service = DocumentLifecycleService(document_service)
        render_document_library(
            document_service,
            structure_service,
            chunk_service,
            embedding_service,
            upload_service,
            lifecycle_service,
            index_state_service,
            rebuild_service,
        )
    elif page == "Vector Index":
        render_vector_index(index_service, embedding_service, index_state_service, rebuild_service)
    elif page == "Retrieval Debug":
        render_retrieval_engine(retriever, document_service, structure_service)
    elif page == "Retrieval Evaluation":
        render_retrieval_evaluation(retriever)
    elif page == "Chat Workspace":
        render_chat_workspace(rag_service, chat_service, index_service, index_state_service, settings, settings.generation_model)
    elif page == "Product Comparison":
        render_product_comparison_workspace(comparison_service, chat_service, index_service, index_state_service, settings, settings.generation_model)
    elif page == "Customer Projects":
        render_customer_projects_workspace(customer_project_service, chat_service, customer_project_export_service, communication_draft_service)
    elif page == "RAG Debug":
        render_rag_debug(rag_service, settings.generation_model)


if __name__ == "__main__":
    main()

