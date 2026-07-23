from src.comparison.criteria import DEFAULT_CRITERIA_IDS, ComparisonCriterion, criteria_catalog, get_criterion
from src.comparison.models import (
    ComparisonContext,
    ComparisonEvidenceStatus,
    ComparisonProductValue,
    ComparisonRecommendation,
    ComparisonRequest,
    ComparisonResult,
    CriterionComparisonResult,
)
from src.comparison.service import ComparisonService, ComparisonValidationError

__all__ = [
    "DEFAULT_CRITERIA_IDS",
    "ComparisonContext",
    "ComparisonCriterion",
    "ComparisonEvidenceStatus",
    "ComparisonProductValue",
    "ComparisonRecommendation",
    "ComparisonRequest",
    "ComparisonResult",
    "ComparisonService",
    "ComparisonValidationError",
    "CriterionComparisonResult",
    "criteria_catalog",
    "get_criterion",
]
