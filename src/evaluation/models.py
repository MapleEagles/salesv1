from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from src.retrieval.models import DEFAULT_TITLE_WEIGHT


class RetrievalEvaluationStatus(str, Enum):
    MATCHED = "matched"
    MISSED = "missed"
    ERROR = "error"


@dataclass(frozen=True)
class RetrievalEvaluationCase:
    id: str
    query: str
    expected_section_titles: tuple[str, ...]
    tags: tuple[str, ...] = ()
    notes: str = ""


@dataclass(frozen=True)
class RetrievalEvaluationResult:
    case_id: str
    query: str
    expected_section_titles: tuple[str, ...]
    returned_section_titles: tuple[str, ...]
    expected_rank: int | None
    top1_hit: bool
    top3_hit: bool
    top5_hit: bool
    reciprocal_rank: float
    status: RetrievalEvaluationStatus
    error_message: str
    returned_scores: tuple[float, ...] = ()
    returned_vector_scores: tuple[float, ...] = ()
    returned_title_scores: tuple[float, ...] = ()
    returned_final_scores: tuple[float, ...] = ()


@dataclass(frozen=True)
class RetrievalEvaluationSummary:
    total_cases: int
    successful_cases: int
    failed_cases: int
    error_cases: int
    top1_accuracy: float
    top3_accuracy: float
    top5_recall: float
    mean_reciprocal_rank: float
    mean_expected_rank: float | None
    results: tuple[RetrievalEvaluationResult, ...]
    generated_at: str
    top_k: int
    fetch_k: int
    minimum_similarity: float
    title_weight: float = DEFAULT_TITLE_WEIGHT
