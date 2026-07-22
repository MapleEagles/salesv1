from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from src.evaluation.models import RetrievalEvaluationCase
from src.retrieval.models import DEFAULT_TITLE_WEIGHT


class AuditClassification(str, Enum):
    DIRECT = "directly answers the query"
    PARTIAL = "partially relevant but not sufficient"
    UNRELATED = "unrelated"


@dataclass(frozen=True)
class RetrievalAuditRecord:
    case_id: str
    query: str
    returned_section_title: str
    classification: AuditClassification
    accepted: bool
    reason: str
    content_excerpt: str


@dataclass(frozen=True)
class QueryReviewRecord:
    case_id: str
    original_query: str
    ambiguity_assessment: str
    recommended_revised_query: str
    reason: str
    current_expected_titles: tuple[str, ...]
    recommended_expected_titles: tuple[str, ...]


@dataclass(frozen=True)
class RetrievalBaselineSettings:
    top_k: int = 5
    fetch_k: int = 20
    minimum_similarity: float = 0.0
    include_neighbors: bool = False
    title_weight: float = DEFAULT_TITLE_WEIGHT


def load_audit_records(path: Path) -> list[RetrievalAuditRecord]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Retrieval audit must be a JSON array.")
    records: list[RetrievalAuditRecord] = []
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ValueError(f"Audit record at index {index} must be an object.")
        records.append(
            RetrievalAuditRecord(
                case_id=_required_str(item, "case_id", index),
                query=_required_str(item, "query", index),
                returned_section_title=_required_str(item, "returned_section_title", index),
                classification=AuditClassification(_required_str(item, "classification", index)),
                accepted=bool(item.get("accepted")),
                reason=_required_str(item, "reason", index),
                content_excerpt=_required_str(item, "content_excerpt", index),
            )
        )
    return records


def accepted_titles_by_case(records: list[RetrievalAuditRecord]) -> dict[str, set[str]]:
    accepted: dict[str, set[str]] = {}
    for record in records:
        if not record.accepted:
            continue
        if record.classification != AuditClassification.DIRECT:
            continue
        accepted.setdefault(record.case_id, set()).add(record.returned_section_title)
    return accepted


def validate_dataset_changes_have_audit_records(
    cases: list[RetrievalEvaluationCase],
    original_expected_titles: dict[str, tuple[str, ...]],
    audit_records: list[RetrievalAuditRecord],
) -> list[str]:
    accepted = accepted_titles_by_case(audit_records)
    errors: list[str] = []
    for case in cases:
        original = set(original_expected_titles.get(case.id, ()))
        added_titles = set(case.expected_section_titles) - original
        for title in sorted(added_titles):
            if title not in accepted.get(case.id, set()):
                errors.append(f"{case.id}: expected title lacks accepted audit record: {title}")
    return errors


def baseline_settings() -> RetrievalBaselineSettings:
    return RetrievalBaselineSettings()


def write_audit_csv(records: list[RetrievalAuditRecord], path: Path) -> None:
    fieldnames = ["case_id", "query", "returned_section_title", "classification", "accepted", "reason", "content_excerpt"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "case_id": record.case_id,
                    "query": record.query,
                    "returned_section_title": record.returned_section_title,
                    "classification": record.classification.value,
                    "accepted": record.accepted,
                    "reason": record.reason,
                    "content_excerpt": record.content_excerpt,
                }
            )


def _required_str(item: dict[str, object], key: str, index: int) -> str:
    value = item.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Audit record at index {index} must include a non-empty '{key}'.")
    return value
