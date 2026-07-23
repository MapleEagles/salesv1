from __future__ import annotations

from dataclasses import replace

from src.chat.presentation import build_chat_answer_display
from src.chat.template_service import TemplateRequestBuilder
from src.comparison.criteria import get_criterion
from src.comparison.models import ComparisonContext, ComparisonRequest, ComparisonResult
from src.comparison.presentation import parse_comparison_answer, parse_recommendation
from src.rag.models import RAGRequest
from src.rag.service import RAGService


MAX_CONTEXT_FIELD_LENGTH = 1200


class ComparisonValidationError(ValueError):
    pass


class ComparisonService:
    def __init__(self, rag_service: RAGService) -> None:
        self.rag_service = rag_service

    def run(self, request: ComparisonRequest, model: str | None = None) -> ComparisonResult:
        validated = validate_request(request)
        template_result = TemplateRequestBuilder().build(
            template_id="product_comparison",
            question=question_from_request(validated),
            field_values={
                "product_names": ", ".join(validated.products),
                "application_context": validated.context.application_context,
                "comparison_priorities": ", ".join(get_criterion(criterion_id).display_name for criterion_id in validated.selected_criteria),
            },
        )
        rag_query = enrich_comparison_query(template_result.rag_query, validated)
        rag_result = self.rag_service.run(RAGRequest(query=rag_query, model=model))
        answer_display = build_chat_answer_display(rag_result)
        metadata = template_result.metadata()
        metadata.update(
            {
                "display_mode": "product_comparison_workspace",
                "products": list(validated.products),
                "selected_criteria": list(validated.selected_criteria),
                "context": validated.context.__dict__,
            }
        )
        answer_display = replace(answer_display, template_metadata=metadata)
        criteria_results, structured, parse_message = parse_comparison_answer(answer_display.answer_text, validated)
        recommendation = parse_recommendation(answer_display.answer_text, validated.products, answer_display.insufficient_evidence)
        return ComparisonResult(
            request=validated,
            criteria_results=criteria_results,
            recommendation=recommendation,
            raw_answer=answer_display.answer_text,
            answer_display=answer_display,
            structured=structured,
            parse_message=parse_message,
        )


def validate_request(request: ComparisonRequest) -> ComparisonRequest:
    products = normalize_products(request.products)
    if len(products) < 2:
        raise ComparisonValidationError("Enter at least two product names or product families.")
    if len(products) > 4:
        raise ComparisonValidationError("Compare no more than four products at a time.")
    if not request.selected_criteria:
        raise ComparisonValidationError("Select at least one comparison criterion.")
    for criterion_id in request.selected_criteria:
        try:
            get_criterion(criterion_id)
        except ValueError as exc:
            raise ComparisonValidationError("Unknown comparison criterion.") from exc
    context = validate_context(request.context)
    return ComparisonRequest(products=products, selected_criteria=tuple(request.selected_criteria), context=context, target_conversation_id=request.target_conversation_id)


def normalize_products(products: tuple[str, ...]) -> tuple[str, ...]:
    output: list[str] = []
    seen: set[str] = set()
    for product in products:
        cleaned = product.strip()
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key in seen:
            raise ComparisonValidationError("Duplicate product names are not allowed.")
        seen.add(key)
        output.append(cleaned)
    return tuple(output)


def validate_context(context: ComparisonContext) -> ComparisonContext:
    values = {}
    for field_name, value in context.__dict__.items():
        cleaned = str(value).strip()
        if len(cleaned) > MAX_CONTEXT_FIELD_LENGTH:
            raise ComparisonValidationError(f"{field_name.replace('_', ' ').title()} is too long.")
        values[field_name] = cleaned
    return ComparisonContext(**values)


def question_from_request(request: ComparisonRequest) -> str:
    return f"Compare these adhesive products or product families for the stated application: {', '.join(request.products)}."


def enrich_comparison_query(base_query: str, request: ComparisonRequest) -> str:
    criteria_lines = [f"- {get_criterion(criterion_id).display_name}: {get_criterion(criterion_id).unit_guidance}" for criterion_id in request.selected_criteria]
    context_lines = [
        ("Application context", request.context.application_context),
        ("Substrates/materials", request.context.substrates_materials),
        ("Service temperature", request.context.service_temperature),
        ("Cure constraints", request.context.cure_constraints),
        ("Process constraints", request.context.process_constraints),
        ("Environmental exposure", request.context.environmental_exposure),
        ("Customer priorities", request.context.customer_priorities),
        ("Additional notes", request.context.additional_notes),
    ]
    return "\n".join(
        [
            base_query,
            "",
            "Product Comparison Workspace contract:",
            "- Produce a markdown table with columns: Criterion, then one column for each exact user-provided product label.",
            "- Each product cell must include a concise source-supported value and one evidence label: [Supported], [Inferred], [Not found], or [Conflicting].",
            "- Do not fill missing values from general knowledge.",
            "- Distinguish not stated from not suitable.",
            "- If evidence is family-level rather than exact SKU evidence, qualify it clearly.",
            "- Include sections named Comparison Summary, Recommendation, Limitations, and Missing Evidence.",
            "",
            "Selected criteria and unit guidance:",
            *criteria_lines,
            "",
            "Application context and constraints:",
            *[f"- {label}: {value}" for label, value in context_lines if value],
        ]
    )
