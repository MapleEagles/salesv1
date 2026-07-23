from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from src.chat.models import ChatAnswerDisplay


class ComparisonEvidenceStatus(str, Enum):
    DIRECTLY_SUPPORTED = "directly_supported"
    INFERRED = "inferred"
    NOT_FOUND = "not_found"
    CONFLICTING = "conflicting"


@dataclass(frozen=True)
class ComparisonContext:
    application_context: str = ""
    substrates_materials: str = ""
    service_temperature: str = ""
    cure_constraints: str = ""
    process_constraints: str = ""
    environmental_exposure: str = ""
    customer_priorities: str = ""
    additional_notes: str = ""


@dataclass(frozen=True)
class ComparisonRequest:
    products: tuple[str, ...]
    selected_criteria: tuple[str, ...]
    context: ComparisonContext = field(default_factory=ComparisonContext)
    target_conversation_id: str | None = None


@dataclass(frozen=True)
class ComparisonProductValue:
    product_name: str
    value: str
    evidence_status: ComparisonEvidenceStatus
    citation_references: tuple[str, ...] = ()
    evidence_excerpt: str = ""
    notes: str = ""

    @property
    def display_value(self) -> str:
        return self.value.strip() or "Not found"


@dataclass(frozen=True)
class CriterionComparisonResult:
    criterion_id: str
    criterion_name: str
    product_values: tuple[ComparisonProductValue, ...]


@dataclass(frozen=True)
class ComparisonRecommendation:
    summary: str
    best_fit_product: str | None
    evidence_status: ComparisonEvidenceStatus
    limitations: str = ""
    missing_information: str = ""


@dataclass(frozen=True)
class ComparisonResult:
    request: ComparisonRequest
    criteria_results: tuple[CriterionComparisonResult, ...]
    recommendation: ComparisonRecommendation
    raw_answer: str
    answer_display: ChatAnswerDisplay
    structured: bool
    parse_message: str | None = None

    def metadata(self) -> dict[str, object]:
        return {
            "display_mode": "product_comparison_workspace",
            "products": list(self.request.products),
            "selected_criteria": list(self.request.selected_criteria),
            "context": self.request.context.__dict__,
            "structured": self.structured,
            "parse_message": self.parse_message,
            "raw_answer": self.raw_answer,
            "criteria_results": [
                {
                    "criterion_id": criterion.criterion_id,
                    "criterion_name": criterion.criterion_name,
                    "product_values": [
                        {
                            "product_name": value.product_name,
                            "value": value.value,
                            "evidence_status": value.evidence_status.value,
                            "citation_references": list(value.citation_references),
                            "evidence_excerpt": value.evidence_excerpt,
                            "notes": value.notes,
                        }
                        for value in criterion.product_values
                    ],
                }
                for criterion in self.criteria_results
            ],
            "recommendation": {
                "summary": self.recommendation.summary if self.recommendation else "",
                "best_fit_product": self.recommendation.best_fit_product if self.recommendation else None,
                "evidence_status": self.recommendation.evidence_status.value if self.recommendation else "not_found",
                "limitations": self.recommendation.limitations if self.recommendation else "",
                "missing_information": self.recommendation.missing_information if self.recommendation else "",
            },
        }
