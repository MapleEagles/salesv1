from __future__ import annotations

import csv
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from src.evaluation.models import (
    RetrievalEvaluationCase,
    RetrievalEvaluationResult,
    RetrievalEvaluationStatus,
    RetrievalEvaluationSummary,
)
from src.retrieval.models import DEFAULT_TITLE_WEIGHT, RetrievalQuery, RetrievalResult, RetrievalStatus


DEFAULT_DATASET_PATH = Path(__file__).resolve().parents[2] / "data" / "evaluation" / "retrieval_eval.json"
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parents[2] / "data" / "evaluation" / "results"


class RetrieverLike(Protocol):
    def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        ...


def normalize_section_title(title: str) -> str:
    return " ".join(title.strip().split())


def load_evaluation_cases(path: Path = DEFAULT_DATASET_PATH) -> list[RetrievalEvaluationCase]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise RuntimeError(f"Unable to read retrieval evaluation dataset: {path}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid retrieval evaluation dataset JSON: {path}") from exc

    if not isinstance(payload, list):
        raise ValueError("Retrieval evaluation dataset must be a JSON array.")

    cases: list[RetrievalEvaluationCase] = []
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ValueError(f"Evaluation case at index {index} must be an object.")
        case_id = _required_str(item, "id", index)
        query = _required_str(item, "query", index)
        expected_titles = item.get("expected_section_titles")
        if not isinstance(expected_titles, list) or not expected_titles:
            raise ValueError(f"Evaluation case '{case_id}' must include expected_section_titles.")
        if not all(isinstance(title, str) and title.strip() for title in expected_titles):
            raise ValueError(f"Evaluation case '{case_id}' has invalid expected_section_titles.")
        tags = item.get("tags", [])
        if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
            raise ValueError(f"Evaluation case '{case_id}' has invalid tags.")
        notes = item.get("notes", "")
        if not isinstance(notes, str):
            raise ValueError(f"Evaluation case '{case_id}' has invalid notes.")
        cases.append(
            RetrievalEvaluationCase(
                id=case_id,
                query=query,
                expected_section_titles=tuple(expected_titles),
                tags=tuple(tags),
                notes=notes,
            )
        )
    return cases


class RetrievalEvaluator:
    def __init__(self, retriever: RetrieverLike) -> None:
        self.retriever = retriever

    def evaluate(
        self,
        cases: list[RetrievalEvaluationCase],
        top_k: int = 5,
        fetch_k: int = 20,
        minimum_similarity: float = 0.0,
        title_weight: float = DEFAULT_TITLE_WEIGHT,
    ) -> RetrievalEvaluationSummary:
        results = tuple(
            self.evaluate_case(
                case,
                top_k=top_k,
                fetch_k=fetch_k,
                minimum_similarity=minimum_similarity,
                title_weight=title_weight,
            )
            for case in cases
        )
        return summarize_results(results, top_k=top_k, fetch_k=fetch_k, minimum_similarity=minimum_similarity, title_weight=title_weight)

    def evaluate_case(
        self,
        case: RetrievalEvaluationCase,
        top_k: int = 5,
        fetch_k: int = 20,
        minimum_similarity: float = 0.0,
        title_weight: float = DEFAULT_TITLE_WEIGHT,
    ) -> RetrievalEvaluationResult:
        query = RetrievalQuery(
            text=case.query,
            top_k=top_k,
            fetch_k=fetch_k,
            minimum_similarity=minimum_similarity,
            document_ids=(),
            section_ids=(),
            chunk_types=(),
            include_neighbors=False,
            title_weight=title_weight,
        )
        try:
            retrieval_result = self.retriever.retrieve(query)
        except (RuntimeError, ValueError, OSError) as exc:
            return _error_result(case, _sanitize_error(exc))

        if retrieval_result.diagnostics.status not in {RetrievalStatus.SUCCESS, RetrievalStatus.NO_RESULTS}:
            return _error_result(case, retrieval_result.diagnostics.message)

        returned_titles = tuple(chunk.section_title for chunk in retrieval_result.chunks)
        returned_scores = tuple(chunk.final_score if chunk.final_score is not None else chunk.similarity_score for chunk in retrieval_result.chunks)
        returned_vector_scores = tuple(chunk.vector_score if chunk.vector_score is not None else chunk.similarity_score for chunk in retrieval_result.chunks)
        returned_title_scores = tuple(chunk.title_score for chunk in retrieval_result.chunks)
        expected_rank = expected_section_rank(case.expected_section_titles, returned_titles)
        status = RetrievalEvaluationStatus.MATCHED if expected_rank is not None else RetrievalEvaluationStatus.MISSED
        reciprocal_rank = 1.0 / expected_rank if expected_rank else 0.0
        return RetrievalEvaluationResult(
            case_id=case.id,
            query=case.query,
            expected_section_titles=case.expected_section_titles,
            returned_section_titles=returned_titles,
            expected_rank=expected_rank,
            top1_hit=expected_rank == 1,
            top3_hit=expected_rank is not None and expected_rank <= 3,
            top5_hit=expected_rank is not None and expected_rank <= 5,
            reciprocal_rank=reciprocal_rank,
            status=status,
            error_message="",
            returned_scores=returned_scores,
            returned_vector_scores=returned_vector_scores,
            returned_title_scores=returned_title_scores,
            returned_final_scores=returned_scores,
        )


def expected_section_rank(expected_titles: tuple[str, ...], returned_titles: tuple[str, ...]) -> int | None:
    normalized_expected = {normalize_section_title(title) for title in expected_titles}
    for index, title in enumerate(returned_titles, start=1):
        if normalize_section_title(title) in normalized_expected:
            return index
    return None


def summarize_results(
    results: tuple[RetrievalEvaluationResult, ...],
    top_k: int,
    fetch_k: int,
    minimum_similarity: float,
    title_weight: float = DEFAULT_TITLE_WEIGHT,
) -> RetrievalEvaluationSummary:
    total = len(results)
    matched = sum(1 for result in results if result.status == RetrievalEvaluationStatus.MATCHED)
    errors = sum(1 for result in results if result.status == RetrievalEvaluationStatus.ERROR)
    matched_ranks = [result.expected_rank for result in results if result.expected_rank is not None]
    return RetrievalEvaluationSummary(
        total_cases=total,
        successful_cases=matched,
        failed_cases=total - matched,
        error_cases=errors,
        top1_accuracy=_ratio(sum(1 for result in results if result.top1_hit), total),
        top3_accuracy=_ratio(sum(1 for result in results if result.top3_hit), total),
        top5_recall=_ratio(sum(1 for result in results if result.top5_hit), total),
        mean_reciprocal_rank=_ratio(sum(result.reciprocal_rank for result in results), total),
        mean_expected_rank=(sum(matched_ranks) / len(matched_ranks)) if matched_ranks else None,
        results=results,
        generated_at=datetime.now(UTC).isoformat(),
        top_k=top_k,
        fetch_k=fetch_k,
        minimum_similarity=minimum_similarity,
        title_weight=title_weight,
    )


def save_evaluation_reports(summary: RetrievalEvaluationSummary, output_dir: Path = DEFAULT_RESULTS_DIR) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = _safe_timestamp(summary.generated_at)
    latest_json = output_dir / "retrieval_eval_latest.json"
    latest_csv = output_dir / "retrieval_eval_latest.csv"
    timestamped_json = output_dir / f"retrieval_eval_{timestamp}.json"
    timestamped_csv = output_dir / f"retrieval_eval_{timestamp}.csv"

    json_payload = _summary_to_json_payload(summary)
    for path in (latest_json, timestamped_json):
        path.write_text(json.dumps(json_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    for path in (latest_csv, timestamped_csv):
        _write_csv(summary, path)
    return latest_json, latest_csv


def _write_csv(summary: RetrievalEvaluationSummary, path: Path) -> None:
    fieldnames = [
        "case_id",
        "query",
        "expected_sections",
        "expected_rank",
        "top1_hit",
        "top3_hit",
        "top5_hit",
        "reciprocal_rank",
        "returned_rank_1",
        "returned_rank_2",
        "returned_rank_3",
        "returned_rank_4",
        "returned_rank_5",
        "returned_rank_1_vector_score",
        "returned_rank_1_title_score",
        "returned_rank_1_final_score",
        "returned_rank_2_vector_score",
        "returned_rank_2_title_score",
        "returned_rank_2_final_score",
        "returned_rank_3_vector_score",
        "returned_rank_3_title_score",
        "returned_rank_3_final_score",
        "returned_rank_4_vector_score",
        "returned_rank_4_title_score",
        "returned_rank_4_final_score",
        "returned_rank_5_vector_score",
        "returned_rank_5_title_score",
        "returned_rank_5_final_score",
        "status",
        "error_message",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in summary.results:
            returned = list(result.returned_section_titles[:5])
            row = {
                "case_id": result.case_id,
                "query": result.query,
                "expected_sections": " | ".join(result.expected_section_titles),
                "expected_rank": result.expected_rank or "",
                "top1_hit": result.top1_hit,
                "top3_hit": result.top3_hit,
                "top5_hit": result.top5_hit,
                "reciprocal_rank": result.reciprocal_rank,
                "status": result.status.value,
                "error_message": result.error_message,
            }
            for index in range(5):
                row[f"returned_rank_{index + 1}"] = returned[index] if index < len(returned) else ""
                row[f"returned_rank_{index + 1}_vector_score"] = result.returned_vector_scores[index] if index < len(result.returned_vector_scores) else ""
                row[f"returned_rank_{index + 1}_title_score"] = result.returned_title_scores[index] if index < len(result.returned_title_scores) else ""
                row[f"returned_rank_{index + 1}_final_score"] = result.returned_final_scores[index] if index < len(result.returned_final_scores) else ""
            writer.writerow(row)


def _summary_to_json_payload(summary: RetrievalEvaluationSummary) -> dict[str, object]:
    payload = asdict(summary)
    for result in payload["results"]:
        result["status"] = result["status"].value
    return payload


def _required_str(item: dict[str, object], key: str, index: int) -> str:
    value = item.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Evaluation case at index {index} must include a non-empty '{key}'.")
    return value


def _error_result(case: RetrievalEvaluationCase, message: str) -> RetrievalEvaluationResult:
    return RetrievalEvaluationResult(
        case_id=case.id,
        query=case.query,
        expected_section_titles=case.expected_section_titles,
        returned_section_titles=(),
        expected_rank=None,
        top1_hit=False,
        top3_hit=False,
        top5_hit=False,
        reciprocal_rank=0.0,
        status=RetrievalEvaluationStatus.ERROR,
        error_message=message,
    )


def _sanitize_error(exc: BaseException) -> str:
    message = str(exc).strip()
    return message.splitlines()[0] if message else "Retrieval evaluation failed."


def _ratio(numerator: float, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _safe_timestamp(value: str) -> str:
    return value.replace(":", "").replace("-", "").replace(".", "").replace("+", "Z")
