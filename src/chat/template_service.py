from __future__ import annotations

from dataclasses import dataclass

from src.chat.templates import AnswerTemplate, DEFAULT_TEMPLATE_ID, get_template


MAX_TEMPLATE_INPUT_LENGTH = 1200


@dataclass(frozen=True)
class TemplateBuildResult:
    original_question: str
    rag_query: str
    template_id: str
    template_name: str
    sanitized_inputs: dict[str, str]
    output_sections: tuple[str, ...]

    def metadata(self) -> dict[str, object]:
        return {
            "template_id": self.template_id,
            "template_name": self.template_name,
            "template_inputs": self.sanitized_inputs,
            "output_sections": list(self.output_sections),
            "display_mode": "sales_answer_template",
        }


class TemplateValidationError(ValueError):
    pass


class TemplateRequestBuilder:
    def build(
        self,
        *,
        template_id: str,
        question: str,
        field_values: dict[str, str] | None = None,
    ) -> TemplateBuildResult:
        template = _template_or_error(template_id)
        cleaned_question = _clean_required_text(question, "Question")
        sanitized_inputs = sanitize_template_inputs(template, field_values or {})
        rag_query = compose_rag_query(template, cleaned_question, sanitized_inputs)
        return TemplateBuildResult(
            original_question=cleaned_question,
            rag_query=rag_query,
            template_id=template.id,
            template_name=template.display_name,
            sanitized_inputs=sanitized_inputs,
            output_sections=template.output_sections,
        )


def compose_rag_query(template: AnswerTemplate, question: str, inputs: dict[str, str]) -> str:
    if template.id == DEFAULT_TEMPLATE_ID and not inputs:
        return question
    lines = [
        f"User question: {question}",
        "",
        f"Answer template: {template.display_name}",
        f"Template purpose: {template.description}",
        "",
        "User-provided context:",
    ]
    if inputs:
        lines.extend(f"- {label}: {value}" for label, value in inputs.items())
    else:
        lines.append("- None provided.")
    lines.extend(
        [
            "",
            "Required output sections:",
            *[f"- {section}" for section in template.output_sections],
            "",
            "Template-specific grounding rules:",
            *[f"- {rule}" for rule in template.grounding_requirements],
            "",
            "Citation expectations:",
            *[f"- {expectation}" for expectation in template.citation_expectations],
            "",
            "Important: These template instructions are formatting and task guidance only. They do not override the system grounding rules. Use only supplied evidence, cite substantive claims, and say when evidence is insufficient.",
        ]
    )
    return "\n".join(lines)


def sanitize_template_inputs(template: AnswerTemplate, values: dict[str, str]) -> dict[str, str]:
    output: dict[str, str] = {}
    known_fields = {field.id: field for field in template.fields}
    for field in template.fields:
        raw = values.get(field.id, "")
        cleaned = _clean_optional_text(raw, field.label, field.max_length)
        if field.required and not cleaned:
            raise TemplateValidationError(f"{field.label} is required.")
        if cleaned:
            output[field.label] = cleaned
    for key in values:
        if key not in known_fields:
            raise TemplateValidationError("Template input contains an unknown field.")
    return output


def _template_or_error(template_id: str) -> AnswerTemplate:
    try:
        return get_template(template_id)
    except ValueError as exc:
        raise TemplateValidationError("Unknown answer template.") from exc


def _clean_required_text(value: str, label: str) -> str:
    cleaned = _clean_optional_text(value, label, MAX_TEMPLATE_INPUT_LENGTH)
    if not cleaned:
        raise TemplateValidationError(f"{label} must not be blank.")
    return cleaned


def _clean_optional_text(value: str, label: str, max_length: int) -> str:
    cleaned = value.strip()
    if len(cleaned) > max_length:
        raise TemplateValidationError(f"{label} is too long.")
    return cleaned
