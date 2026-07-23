from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from src.comparison.models import ComparisonContext, ComparisonRecommendation, CriterionComparisonResult


class ExportFormat(str, Enum):
    DOCX = "docx"
    PDF = "pdf"
    CSV = "csv"


@dataclass(frozen=True)
class ExportableComparison:
    title: str
    generated_at: str
    products: tuple[str, ...]
    criteria: tuple[str, ...]
    context: ComparisonContext
    criteria_results: tuple[CriterionComparisonResult, ...]
    recommendation: ComparisonRecommendation | None
    raw_grounded_answer: str
    citations: tuple[str, ...]
    source_summaries: tuple[dict[str, str], ...]
    structured: bool
    parse_message: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class ExportFile:
    filename: str
    mime_type: str
    content: bytes
    format: ExportFormat
    generated_at: str


@dataclass(frozen=True)
class ExportValidationSummary:
    source_count: int
    structured: bool
    raw_fallback_used: bool
    criteria_count: int
    product_count: int
