from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime

from src.chat.models import ChatWorkspaceMessage
from src.comparison.export.csv_exporter import export_csv
from src.comparison.export.docx_exporter import export_docx
from src.comparison.export.filenames import safe_export_filename
from src.comparison.export.models import ExportFile, ExportFormat, ExportableComparison
from src.comparison.export.pdf_exporter import export_pdf
from src.comparison.export.sanitization import sanitize_text
from src.comparison.models import (
    ComparisonContext,
    ComparisonEvidenceStatus,
    ComparisonProductValue,
    ComparisonRecommendation,
    ComparisonResult,
    CriterionComparisonResult,
)


class ExportValidationError(ValueError):
    pass


class ComparisonExportService:
    def from_result(self, result: ComparisonResult) -> ExportableComparison:
        source_summaries = tuple(_source_to_summary(source) for source in result.answer_display.sources)
        citations = tuple(result.answer_display.cited_evidence_ids)
        return validate_exportable(
            ExportableComparison(
                title=f"Product Comparison: {' vs '.join(result.request.products)}",
                generated_at=utc_now_iso(),
                products=result.request.products,
                criteria=result.request.selected_criteria,
                context=result.request.context,
                criteria_results=result.criteria_results,
                recommendation=result.recommendation,
                raw_grounded_answer=result.raw_answer,
                citations=citations,
                source_summaries=source_summaries,
                structured=result.structured,
                parse_message=result.parse_message,
                metadata=result.metadata(),
            )
        )

    def from_chat_message(self, message: ChatWorkspaceMessage) -> ExportableComparison:
        metadata = {}
        if message.answer and message.answer.template_metadata:
            metadata = message.answer.template_metadata.get("comparison", message.answer.template_metadata)
        if not isinstance(metadata, dict):
            raise ExportValidationError("Saved comparison metadata is not exportable.")
        products = tuple(str(product) for product in metadata.get("products", []) if str(product).strip())
        selected_criteria = tuple(str(criterion) for criterion in metadata.get("selected_criteria", []) if str(criterion).strip())
        context = _context_from_metadata(metadata.get("context"))
        criteria_results = _criteria_results_from_metadata(metadata.get("criteria_results"), products)
        recommendation = _recommendation_from_metadata(metadata.get("recommendation"))
        raw_answer = str(metadata.get("raw_answer") or message.content or "")
        source_summaries = tuple(_source_to_summary(source) for source in (message.answer.sources if message.answer else ()))
        citations = tuple(message.answer.cited_evidence_ids if message.answer else ())
        return validate_exportable(
            ExportableComparison(
                title=f"Product Comparison: {' vs '.join(products)}" if products else "Product Comparison",
                generated_at=message.timestamp,
                products=products,
                criteria=selected_criteria,
                context=context,
                criteria_results=criteria_results,
                recommendation=recommendation,
                raw_grounded_answer=raw_answer,
                citations=citations,
                source_summaries=source_summaries,
                structured=bool(metadata.get("structured")),
                parse_message=str(metadata.get("parse_message") or "") or None,
                metadata=metadata,
            )
        )

    def export(self, comparison: ExportableComparison, export_format: ExportFormat) -> ExportFile:
        comparison = validate_exportable(comparison)
        generated_at = utc_now_iso()
        if export_format == ExportFormat.CSV:
            content = export_csv(comparison)
            mime_type = "text/csv"
        elif export_format == ExportFormat.DOCX:
            content = export_docx(comparison)
            mime_type = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        elif export_format == ExportFormat.PDF:
            content = export_pdf(comparison)
            mime_type = "application/pdf"
        else:
            raise ExportValidationError("Unsupported export format.")
        return ExportFile(
            filename=safe_export_filename(comparison.products, export_format.value, generated_at),
            mime_type=mime_type,
            content=content,
            format=export_format,
            generated_at=generated_at,
        )


def validate_exportable(comparison: ExportableComparison) -> ExportableComparison:
    if len(comparison.products) < 2:
        raise ExportValidationError("At least two products are required for export.")
    if not comparison.criteria:
        raise ExportValidationError("At least one criterion is required for export.")
    sanitized_sources = tuple(_sanitize_source_summary(source) for source in comparison.source_summaries)
    sanitized_raw = sanitize_text(comparison.raw_grounded_answer)
    return replace(comparison, source_summaries=sanitized_sources, raw_grounded_answer=sanitized_raw)


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _source_to_summary(source: object) -> dict[str, str]:
    return {
        "evidence_id": sanitize_text(getattr(source, "evidence_id", "")),
        "source_name": sanitize_text(getattr(source, "source_name", "")),
        "pages": sanitize_text(getattr(source, "pages", "")),
        "section_title": sanitize_text(getattr(source, "section_title", "")),
        "chunk_id": sanitize_text(getattr(source, "chunk_id", "")),
        "excerpt": sanitize_text(getattr(source, "excerpt", ""), 700),
    }


def _sanitize_source_summary(source: dict[str, str]) -> dict[str, str]:
    return {str(key): sanitize_text(str(value), 700 if key == "excerpt" else None) for key, value in source.items()}


def _context_from_metadata(value: object) -> ComparisonContext:
    data = value if isinstance(value, dict) else {}
    return ComparisonContext(**{field: sanitize_text(str(data.get(field, ""))) for field in ComparisonContext.__dataclass_fields__})


def _criteria_results_from_metadata(value: object, products: tuple[str, ...]) -> tuple[CriterionComparisonResult, ...]:
    if not isinstance(value, list):
        return ()
    output: list[CriterionComparisonResult] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        product_values = tuple(_product_value_from_metadata(raw, products) for raw in item.get("product_values", []) if isinstance(raw, dict))
        output.append(
            CriterionComparisonResult(
                criterion_id=sanitize_text(str(item.get("criterion_id", ""))),
                criterion_name=sanitize_text(str(item.get("criterion_name", ""))),
                product_values=product_values,
            )
        )
    return tuple(output)


def _product_value_from_metadata(value: dict[str, object], products: tuple[str, ...]) -> ComparisonProductValue:
    status_value = str(value.get("evidence_status", "not_found"))
    try:
        status = ComparisonEvidenceStatus(status_value)
    except ValueError:
        status = ComparisonEvidenceStatus.NOT_FOUND
    product_name = sanitize_text(str(value.get("product_name", "")))
    if product_name and product_name not in products:
        product_name = product_name
    return ComparisonProductValue(
        product_name=product_name,
        value=sanitize_text(str(value.get("value", "")), 240),
        evidence_status=status,
        citation_references=tuple(str(item) for item in value.get("citation_references", []) if item),
        evidence_excerpt=sanitize_text(str(value.get("evidence_excerpt", "")), 700),
        notes=sanitize_text(str(value.get("notes", "")), 240),
    )


def _recommendation_from_metadata(value: object) -> ComparisonRecommendation | None:
    if not isinstance(value, dict):
        return None
    try:
        status = ComparisonEvidenceStatus(str(value.get("evidence_status", "not_found")))
    except ValueError:
        status = ComparisonEvidenceStatus.NOT_FOUND
    return ComparisonRecommendation(
        summary=sanitize_text(str(value.get("summary", ""))),
        best_fit_product=sanitize_text(str(value.get("best_fit_product", ""))) or None,
        evidence_status=status,
        limitations=sanitize_text(str(value.get("limitations", ""))),
        missing_information=sanitize_text(str(value.get("missing_information", ""))),
    )
