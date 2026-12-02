
import argparse
import json
from pathlib import Path

from app.evaluation.retrieval_evaluator import (
    DEFAULT_DATASET_PATH,
    evaluate_retrieval,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate RAG retrieval performance."
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to the evaluation JSON dataset.",
    )

    args = parser.parse_args()

    results = evaluate_retrieval(dataset_path=args.dataset)

    print("\n============= RAG RETRIEVAL EVALUATION =============")
    print(f"Dataset: {args.dataset}")
    print(
        f"Questions: {results['total_questions']} | "
        f"Answerable: {results['answerable_questions']} | "
        f"Unanswerable: {results['unanswerable_questions']}"
    )

    print("\n============= METRIC SUMMARY =============")
    print(json.dumps(results["summary"], indent=4))

    print("\n============= QUESTION-LEVEL RESULTS =============")

    for result in results["results"]:
        print(f"\nQuestion: {result['question_id']}")
        print(result["question"])
        print("Retrieved chunks:", result["retrieved_chunk_ids"])
        print("Metrics:", result["metrics"])


if __name__ == "__main__":
    main()
