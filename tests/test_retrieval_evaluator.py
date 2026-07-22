from __future__ import annotations

import json
from pathlib import Path

from src.evaluation.audit import (
    AuditClassification,
    RetrievalAuditRecord,
    accepted_titles_by_case,
    baseline_settings,
    load_audit_records,
    validate_dataset_changes_have_audit_records,
)
from src.evaluation.models import RetrievalEvaluationCase, RetrievalEvaluationStatus
from src.evaluation.retrieval_evaluator import (
    RetrievalEvaluator,
    expected_section_rank,
    load_evaluation_cases,
    save_evaluation_reports,
)
from src.retrieval.models import DEFAULT_TITLE_WEIGHT, RetrievalDiagnostics, RetrievalQuery, RetrievalResult, RetrievalStatus, RetrievedChunk


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class MockRetriever:
    def __init__(self, responses: list[RetrievalResult | RuntimeError]) -> None:
        self.responses = responses
        self.queries: list[RetrievalQuery] = []

    def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        self.queries.append(query)
        response = self.responses.pop(0)
        if isinstance(response, RuntimeError):
            raise response
        return response


def make_case(case_id: str = "case", expected: tuple[str, ...] = ("Expected Section",)) -> RetrievalEvaluationCase:
    return RetrievalEvaluationCase(case_id, "query", expected)


def make_result(section_titles: list[str], status: RetrievalStatus = RetrievalStatus.SUCCESS) -> RetrievalResult:
    chunks = tuple(
        RetrievedChunk(
            chunk_id=f"chunk-{index}",
            document_id="doc",
            document_title="doc.pdf",
            section_id=f"section-{index}",
            section_title=title,
            chunk_type="section",
            text="evidence",
            rank=index,
            raw_distance=float(index),
            similarity_score=1.0 / (index + 1),
            metadata={},
        )
        for index, title in enumerate(section_titles, start=1)
    )
    return RetrievalResult(
        RetrievalQuery("query"),
        chunks,
        RetrievalDiagnostics(status, "ok" if status == RetrievalStatus.SUCCESS else "not ready"),
    )


def test_evaluation_dataset_loading(tmp_path: Path) -> None:
    dataset = tmp_path / "retrieval_eval.json"
    dataset.write_text(
        json.dumps(
            [
                {
                    "id": "case_001",
                    "query": "query",
                    "expected_section_titles": ["Section A"],
                    "tags": ["tag"],
                    "notes": "note",
                }
            ]
        ),
        encoding="utf-8",
    )

    cases = load_evaluation_cases(dataset)

    assert cases == [RetrievalEvaluationCase("case_001", "query", ("Section A",), ("tag",), "note")]


def test_exact_normalized_title_matching() -> None:
    rank = expected_section_rank(("  Expected   Section  ",), ("Other", "Expected Section"))

    assert rank == 2
    assert expected_section_rank(("expected section",), ("Expected Section",)) is None


def test_expected_section_at_rank_1() -> None:
    evaluator = RetrievalEvaluator(MockRetriever([make_result(["Expected Section", "Other"])]))

    summary = evaluator.evaluate([make_case()])

    assert summary.results[0].expected_rank == 1
    assert summary.results[0].top1_hit is True
    assert summary.results[0].reciprocal_rank == 1.0


def test_expected_section_at_rank_3() -> None:
    evaluator = RetrievalEvaluator(MockRetriever([make_result(["A", "B", "Expected Section"])]))

    summary = evaluator.evaluate([make_case()])

    assert summary.results[0].expected_rank == 3
    assert summary.results[0].top1_hit is False
    assert summary.results[0].top3_hit is True
    assert summary.results[0].reciprocal_rank == 1 / 3


def test_no_expected_section_returned() -> None:
    evaluator = RetrievalEvaluator(MockRetriever([make_result(["A", "B"])]))

    summary = evaluator.evaluate([make_case()])

    assert summary.results[0].expected_rank is None
    assert summary.results[0].status == RetrievalEvaluationStatus.MISSED
    assert summary.results[0].reciprocal_rank == 0.0


def test_multiple_acceptable_expected_sections() -> None:
    evaluator = RetrievalEvaluator(MockRetriever([make_result(["B", "A"])]))
    case = make_case(expected=("A", "B"))

    summary = evaluator.evaluate([case])

    assert summary.results[0].expected_rank == 1


def test_unrelated_alternative_section_is_not_accepted() -> None:
    evaluator = RetrievalEvaluator(MockRetriever([make_result(["Related but not explicitly accepted"])]))
    case = make_case(expected=("Accepted Section",))

    summary = evaluator.evaluate([case])

    assert summary.results[0].expected_rank is None
    assert summary.results[0].status == RetrievalEvaluationStatus.MISSED


def test_aggregate_metrics() -> None:
    evaluator = RetrievalEvaluator(
        MockRetriever(
            [
                make_result(["Expected Section"]),
                make_result(["A", "B", "Expected Section"]),
                make_result(["A"]),
            ]
        )
    )

    summary = evaluator.evaluate([make_case("one"), make_case("two"), make_case("three")])

    assert summary.total_cases == 3
    assert summary.successful_cases == 2
    assert summary.failed_cases == 1
    assert summary.top1_accuracy == 1 / 3
    assert summary.top3_accuracy == 2 / 3
    assert summary.top5_recall == 2 / 3
    assert summary.mean_reciprocal_rank == (1 + 1 / 3) / 3
    assert summary.mean_expected_rank == 2


def test_one_failed_retrieval_does_not_stop_remaining_cases() -> None:
    evaluator = RetrievalEvaluator(MockRetriever([RuntimeError("boom\ntrace"), make_result(["Expected Section"])]))

    summary = evaluator.evaluate([make_case("bad"), make_case("good")])

    assert [result.status for result in summary.results] == [
        RetrievalEvaluationStatus.ERROR,
        RetrievalEvaluationStatus.MATCHED,
    ]
    assert summary.results[0].error_message == "boom"
    assert summary.results[1].top1_hit is True


def test_retriever_query_settings_are_configurable() -> None:
    retriever = MockRetriever([make_result(["Expected Section"])])
    evaluator = RetrievalEvaluator(retriever)

    evaluator.evaluate([make_case()], top_k=7, fetch_k=30, minimum_similarity=0.25, title_weight=0.1)

    query = retriever.queries[0]
    assert query.top_k == 7
    assert query.fetch_k == 30
    assert query.minimum_similarity == 0.25
    assert query.title_weight == 0.1
    assert query.include_neighbors is False
    assert query.document_ids == ()
    assert query.section_ids == ()
    assert query.chunk_types == ()


def test_csv_and_json_result_creation(tmp_path: Path) -> None:
    evaluator = RetrievalEvaluator(MockRetriever([make_result(["Expected Section"])]))
    summary = evaluator.evaluate([make_case()])

    latest_json, latest_csv = save_evaluation_reports(summary, tmp_path)

    assert latest_json.name == "retrieval_eval_latest.json"
    assert latest_csv.name == "retrieval_eval_latest.csv"
    assert latest_json.exists()
    assert latest_csv.exists()
    assert "Expected Section" in latest_json.read_text(encoding="utf-8")
    csv_text = latest_csv.read_text(encoding="utf-8")
    assert "case_id,query,expected_sections" in csv_text
    assert "returned_rank_1" in csv_text
    assert "returned_rank_1_vector_score" in csv_text
    assert "returned_rank_1_title_score" in csv_text
    assert "returned_rank_1_final_score" in csv_text
    assert list(tmp_path.glob("retrieval_eval_*.json"))
    assert list(tmp_path.glob("retrieval_eval_*.csv"))


def test_audit_classification_structure(tmp_path: Path) -> None:
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(
        json.dumps(
            [
                {
                    "case_id": "case",
                    "query": "query",
                    "returned_section_title": "Section",
                    "classification": "directly answers the query",
                    "accepted": True,
                    "reason": "Directly answers the stated intent.",
                    "content_excerpt": "Short supporting excerpt.",
                }
            ]
        ),
        encoding="utf-8",
    )

    records = load_audit_records(audit_path)

    assert records == [
        RetrievalAuditRecord(
            case_id="case",
            query="query",
            returned_section_title="Section",
            classification=AuditClassification.DIRECT,
            accepted=True,
            reason="Directly answers the stated intent.",
            content_excerpt="Short supporting excerpt.",
        )
    ]


def test_accepted_alternatives_are_explicit() -> None:
    records = [
        RetrievalAuditRecord("case", "query", "Accepted", AuditClassification.DIRECT, True, "reason", "excerpt"),
        RetrievalAuditRecord("case", "query", "Not Accepted", AuditClassification.DIRECT, False, "reason", "excerpt"),
    ]

    assert accepted_titles_by_case(records) == {"case": {"Accepted"}}


def test_partially_relevant_sections_are_not_counted_as_accepted() -> None:
    records = [
        RetrievalAuditRecord("case", "query", "Partial", AuditClassification.PARTIAL, True, "reason", "excerpt"),
        RetrievalAuditRecord("case", "query", "Direct", AuditClassification.DIRECT, True, "reason", "excerpt"),
    ]

    assert accepted_titles_by_case(records) == {"case": {"Direct"}}


def test_dataset_changes_require_an_audit_record() -> None:
    cases = [RetrievalEvaluationCase("case", "query", ("Original", "Added"))]
    original = {"case": ("Original",)}
    accepted_records = [RetrievalAuditRecord("case", "query", "Added", AuditClassification.DIRECT, True, "reason", "excerpt")]
    missing_records = [RetrievalAuditRecord("case", "query", "Other", AuditClassification.DIRECT, True, "reason", "excerpt")]

    assert validate_dataset_changes_have_audit_records(cases, original, accepted_records) == []
    assert validate_dataset_changes_have_audit_records(cases, original, missing_records) == [
        "case: expected title lacks accepted audit record: Added"
    ]


def test_default_retrieval_evaluation_settings_use_selected_title_weight() -> None:
    settings = baseline_settings()

    assert settings.top_k == 5
    assert settings.fetch_k == 20
    assert settings.minimum_similarity == 0.0
    assert settings.include_neighbors is False
    assert settings.title_weight == DEFAULT_TITLE_WEIGHT


def test_cli_accepts_title_weight_argument() -> None:
    script_text = (PROJECT_ROOT / "scripts" / "evaluate_retrieval.py").read_text(encoding="utf-8")

    assert "--title-weight" in script_text
    assert "title_weight=args.title_weight" in script_text
