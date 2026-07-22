from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings, initialize_data_directories
from src.database import get_database_path
from src.embedding.embedding_service import EmbeddingService
from src.evaluation.retrieval_evaluator import (
    DEFAULT_DATASET_PATH,
    DEFAULT_RESULTS_DIR,
    RetrievalEvaluator,
    load_evaluation_cases,
    save_evaluation_reports,
)
from src.retrieval.models import DEFAULT_TITLE_WEIGHT
from src.retrieval.retriever import Retriever
from src.vector_index.chroma_store import ChromaVectorStore
from src.vector_index.config import get_vector_index_config
from src.vector_index.models import EmbeddingProfile


def main() -> int:
    parser = argparse.ArgumentParser(description="Run retrieval evaluation cases.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--fetch-k", type=int, default=20)
    parser.add_argument("--minimum-similarity", type=float, default=0.0)
    parser.add_argument("--title-weight", type=float, default=DEFAULT_TITLE_WEIGHT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()

    try:
        settings = get_settings()
        initialize_data_directories(settings)
        database_path = get_database_path(settings.database_dir)
        embedding_service = EmbeddingService(database_path=database_path)
        vector_index_config = get_vector_index_config()
        embedding_profile = EmbeddingProfile(
            provider=embedding_service.provider.provider_name(),
            model=embedding_service.provider.model_name(),
            dimension=embedding_service.provider.dimension(),
        )
        vector_store = ChromaVectorStore(settings.chroma_dir, embedding_profile, vector_index_config)
        retriever = Retriever(
            database_path=database_path,
            embedding_provider=embedding_service.provider,
            vector_store=vector_store,
            profile=embedding_profile,
            config=vector_index_config,
        )
        cases = load_evaluation_cases(args.dataset)
        summary = RetrievalEvaluator(retriever).evaluate(
            cases,
            top_k=args.top_k,
            fetch_k=args.fetch_k,
            minimum_similarity=args.minimum_similarity,
            title_weight=args.title_weight,
        )
        latest_json, latest_csv = save_evaluation_reports(summary, args.output_dir)
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"Retrieval evaluation failed: {_clean_error(exc)}", file=sys.stderr)
        return 1

    print(f"Total cases: {summary.total_cases}")
    print(f"Successful: {summary.successful_cases}")
    print(f"Errors: {summary.error_cases}")
    print(f"Top-1 Accuracy: {summary.top1_accuracy:.3f}")
    print(f"Top-3 Accuracy: {summary.top3_accuracy:.3f}")
    print(f"Top-5 Recall: {summary.top5_recall:.3f}")
    print(f"MRR: {summary.mean_reciprocal_rank:.3f}")
    print(f"Title Weight: {summary.title_weight:.2f}")
    print(f"JSON report: {latest_json}")
    print(f"CSV report: {latest_csv}")

    missed = [result for result in summary.results if not result.top5_hit or result.error_message]
    if missed:
        print("")
        print("Failed or missed cases:")
        for result in missed:
            print(f"- {result.case_id}: {result.query}")
            print(f"  Expected: {' | '.join(result.expected_section_titles)}")
            print(f"  Actual Top 5: {' | '.join(result.returned_section_titles[:5]) or '(none)'}")
            print(f"  Best expected rank: {result.expected_rank or '(not found)'}")
            if result.error_message:
                print(f"  Error: {result.error_message}")
    return 0


def _clean_error(exc: BaseException) -> str:
    message = str(exc).strip()
    return message.splitlines()[0] if message else "Unknown error."


if __name__ == "__main__":
    raise SystemExit(main())
