
import argparse
import json
from pathlib import Path

from app.evaluation.retrieval_analysis import analyze_retrieval_results
from app.evaluation.retrieval_evaluator import (
    DEFAULT_DATASET_PATH,
    RETRIEVAL_STRATEGIES,
    evaluate_retrieval,
)


def print_evaluation_report(results: dict, dataset_path: str) -> None:
    """Print metrics and failure analysis for one retrieval strategy."""

    analysis = analyze_retrieval_results(results)

    print("\n" + "=" * 65)
    print(f"RETRIEVAL STRATEGY: {results['retrieval_strategy'].upper()}")
    print("=" * 65)

    print("\n============= RETRIEVAL FAILURE ANALYSIS =============")
    print(f"Total evaluated: {analysis['total_evaluated_questions']}")

    for category, details in analysis["categories"].items():
        print(f"\n{category.upper()}")
        print(f"Count: {details['count']}")
        print(f"Percentage: {details['percentage']}%")
        print(f"Questions: {details['question_ids']}")

    print("\n============= RAG RETRIEVAL EVALUATION =============")
    print(f"Dataset: {dataset_path}")
    print(
        f"Questions: {results['total_questions']} | "
        f"Answerable: {results['answerable_questions']} | "
        f"Unanswerable: {results['unanswerable_questions']}"
    )

    print("\n============= METRIC SUMMARY =============")
    print(json.dumps(results["summary"], indent=4))

    print("\n============= CANDIDATE RECALL SUMMARY =============")
    print(json.dumps(results["candidate_recall_summary"], indent=4))

    print("\n============= QUESTION-LEVEL RESULTS =============")

    for result in results["results"]:
        print(f"\nQuestion: {result['question_id']}")
        print(result["question"])

        if result["question_id"] in {"ET13", "ET18", "ET26", "ET28"}:
            print(
                "Semantic candidates:",
                result["semantic_candidate_chunk_ids"],
            )
            print(
                "Full-text candidates:",
                result["full_text_candidate_chunk_ids"],
            )

            print("Relevant chunk diagnostics:")

            for diagnostic in result["relevant_chunk_diagnostics"]:
                print(
                    f"  Chunk {diagnostic['chunk_id']} | "
                    f"Semantic rank: {diagnostic['semantic_rank']} | "
                    f"Full-text rank: {diagnostic['full_text_rank']} | "
                    f"RRF score: {diagnostic['rrf_score']}"
                )


        print("Retrieved chunks:", result["retrieved_chunk_ids"])
        print("Metrics:", result["metrics"])
        print("Candidate recall:", result["candidate_recall"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate RAG retrieval performance."
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default=str(DEFAULT_DATASET_PATH),
        help="Path to the evaluation JSON dataset.",
    )

    parser.add_argument(
        "--strategy",
        choices=[*RETRIEVAL_STRATEGIES, "all"],
        default="semantic",
        help="Retrieval strategy to evaluate.",
    )

    args = parser.parse_args()

    strategies = (
        RETRIEVAL_STRATEGIES
        if args.strategy == "all"
        else (args.strategy,)
    )

    all_results = []

    for strategy in strategies:
        results = evaluate_retrieval(
            dataset_path=Path(args.dataset),
            retrieval_strategy=strategy,
        )

        print_evaluation_report(results, args.dataset)
        all_results.append(results)

    if len(all_results) > 1:
        print("\n" + "=" * 65)
        print("RETRIEVAL STRATEGY COMPARISON")
        print("=" * 65)

        for result in all_results:
            print(
                f"\n{result['retrieval_strategy']}: "
                f"{json.dumps(result['summary'])}"
            )


if __name__ == "__main__":
    main()
