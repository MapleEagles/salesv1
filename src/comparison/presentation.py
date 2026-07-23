from __future__ import annotations

import re

from src.comparison.criteria import get_criterion
from src.comparison.models import (
    ComparisonEvidenceStatus,
    ComparisonProductValue,
    ComparisonRecommendation,
    ComparisonRequest,
    ComparisonResult,
    CriterionComparisonResult,
)


STATUS_LABELS = {
    ComparisonEvidenceStatus.DIRECTLY_SUPPORTED: "Supported",
    ComparisonEvidenceStatus.INFERRED: "Inferred",
    ComparisonEvidenceStatus.NOT_FOUND: "Not found",
    ComparisonEvidenceStatus.CONFLICTING: "Conflicting",
}


def comparison_table_rows(result: ComparisonResult) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for criterion in result.criteria_results:
        row = {"Criterion": criterion.criterion_name}
        for value in criterion.product_values:
            row[value.product_name] = f"{value.display_value}\n[{STATUS_LABELS[value.evidence_status]}]"
        rows.append(row)
    return rows


def parse_comparison_answer(raw_answer: str, request: ComparisonRequest) -> tuple[tuple[CriterionComparisonResult, ...], bool, str | None]:
    parsed_table = _parse_markdown_table(raw_answer, request.products)
    criteria_results: list[CriterionComparisonResult] = []
    any_structured = False
    for criterion_id in request.selected_criteria:
        criterion = get_criterion(criterion_id)
        row_values = parsed_table.get(_normalize(criterion.display_name), {})
        product_values: list[ComparisonProductValue] = []
        for product in request.products:
            cell = row_values.get(_normalize(product), "")
            if cell:
                any_structured = True
            product_values.append(value_from_cell(product, cell))
        criteria_results.append(
            CriterionComparisonResult(
                criterion_id=criterion.id,
                criterion_name=criterion.display_name,
                product_values=tuple(product_values),
            )
        )
    message = None if any_structured else "Structured comparison could not be fully extracted; showing raw grounded answer below."
    return tuple(criteria_results), any_structured, message


def parse_recommendation(raw_answer: str, products: tuple[str, ...], insufficient_evidence: bool) -> ComparisonRecommendation:
    summary = _section_text(raw_answer, "Recommendation") or _section_text(raw_answer, "Comparison Summary") or ""
    best_fit = None
    if not insufficient_evidence:
        match = re.search(r"Best[- ]fit product\s*[:：]\s*(.+)", summary, flags=re.IGNORECASE)
        if match:
            candidate = match.group(1).strip().splitlines()[0]
            best_fit = next((product for product in products if _normalize(product) in _normalize(candidate)), None)
    status = ComparisonEvidenceStatus.NOT_FOUND if insufficient_evidence or not summary else ComparisonEvidenceStatus.DIRECTLY_SUPPORTED
    return ComparisonRecommendation(
        summary=summary or "No grounded recommendation could be extracted.",
        best_fit_product=best_fit,
        evidence_status=status,
        limitations=_section_text(raw_answer, "Limitations") or "",
        missing_information=_section_text(raw_answer, "Missing Evidence") or "",
    )


def value_from_cell(product_name: str, cell: str) -> ComparisonProductValue:
    cleaned = _clean_cell(cell)
    status = status_from_text(cleaned)
    citations = tuple(dict.fromkeys(re.findall(r"\[E\d+\]", cleaned)))
    value = re.sub(r"\[(?:Supported|Directly Supported|Inferred|Not found|Not stated|Conflicting)\]", "", cleaned, flags=re.IGNORECASE).strip()
    if not value or status == ComparisonEvidenceStatus.NOT_FOUND:
        value = ""
    return ComparisonProductValue(
        product_name=product_name,
        value=value,
        evidence_status=status,
        citation_references=citations,
        evidence_excerpt=truncate_excerpt(value, 240),
        notes="Family-level or inferred evidence must be treated as qualified." if "family" in cleaned.casefold() else "",
    )


def status_from_text(text: str) -> ComparisonEvidenceStatus:
    lowered = text.casefold()
    if "conflicting" in lowered or "conflict" in lowered:
        return ComparisonEvidenceStatus.CONFLICTING
    if "not found" in lowered or "not stated" in lowered or "missing" in lowered:
        return ComparisonEvidenceStatus.NOT_FOUND
    if "inferred" in lowered:
        return ComparisonEvidenceStatus.INFERRED
    if text.strip():
        return ComparisonEvidenceStatus.DIRECTLY_SUPPORTED
    return ComparisonEvidenceStatus.NOT_FOUND


def truncate_excerpt(text: str, limit: int) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    cleaned = re.sub(r"[A-Za-z]:[\\/][^\s]+", "[local path removed]", cleaned)
    if len(cleaned) <= limit:
        return cleaned
    return f"{cleaned[: max(limit - 22, 0)].rstrip()} [excerpt truncated]"


def _parse_markdown_table(raw_answer: str, products: tuple[str, ...]) -> dict[str, dict[str, str]]:
    lines = [line.strip() for line in raw_answer.splitlines() if "|" in line]
    if len(lines) < 2:
        return {}
    header = [_clean_cell(part) for part in lines[0].strip("|").split("|")]
    if len(header) < 2 or "criterion" not in header[0].casefold():
        return {}
    product_columns = {_normalize(name): index for index, name in enumerate(header)}
    if not all(_normalize(product) in product_columns for product in products):
        return {}
    output: dict[str, dict[str, str]] = {}
    for line in lines[2:]:
        cells = [_clean_cell(part) for part in line.strip("|").split("|")]
        if len(cells) < len(header):
            cells.extend([""] * (len(header) - len(cells)))
        criterion = _normalize(cells[0])
        output[criterion] = {
            _normalize(product): cells[product_columns[_normalize(product)]]
            for product in products
        }
    return output


def _section_text(raw_answer: str, heading: str) -> str:
    pattern = re.compile(
        rf"(?ims)^\s*(?:#+\s*)?{re.escape(heading)}\s*[:：]?\s*$\n(?P<body>.*?)(?=^\s*(?:#+\s*)?[A-Za-z][A-Za-z0-9 \-/&]+\s*[:：]?\s*$|\Z)"
    )
    match = pattern.search(raw_answer)
    return match.group("body").strip() if match else ""


def _clean_cell(value: str) -> str:
    return re.sub(r"\s+", " ", value.replace("<br>", " ")).strip()


def _normalize(value: str) -> str:
    return re.sub(r"[\W_]+", "", value.casefold())
