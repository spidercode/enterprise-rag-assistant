import json
from pathlib import Path

from app.evaluation.answer_quality_evaluator import evaluate_answer_quality

OUTPUT_PATH = (
    Path(__file__).resolve().parents[1]
    / "evaluation-results"
    / "answer-quality-results.json"
)

def main() -> None :
    """Run answer queality evaluation and display summary metrics."""

    results = evaluate_answer_quality()

    summary = results["summary"]

    print("\n=== RAG Answer Quality Evaluation ===")
    print(f"Dataset: {results['dataset_name']}")
    print(f"Total questions: {summary['total_questions']}")
    print(f"Answerable questions: {summary['answerable_questions']}")
    print(f"Unanswerable questions: {summary['unanswerable_questions']}")

    print(
        "Average context precision: "
        f"{summary['average_context_precision']:.4f}"
    )

    print(
        "Answerability correctness rate: "
        f"{summary['answerability_correctness_rate']:.4f}"
    )

    print(
        f"Average Answer Correctness: "
        f"{summary['average_answer_correctness']:.4f}"
    )

    print(
        f"Average Faithfulness: "
        f"{summary['average_faithfulness']:.4f}"
    )

    print(
        f"Average Evidence Attribution: "
        f"{summary['average_evidence_attribution']:.4f}"
    )

    print("\n=== Per-Question Results ===")

    for result in results["results"]:
        print(f"\nQuestion ID: {result['question_id']}")
        print(f"Question: {result['question']}")
        print(f"Context Precision: {result['context_precision']:.4f}")
        print(f"Answer status: {result['answer_status']}")
        print(
            "Answerability Correctness: "
            f"{result['answerability_correctness']:.4f}"
        )
        print(f"Generated Answer: {result['generated_answer']}")
        print(f"Retrieved Chunk IDs: {result['retrieved_chunk_ids']}")
        print(f"Answer Correctness: {result['answer_correctness']}")
        print(f"Faithfulness: {result['faithfulness']}")
        print(f"Evidence Attribution: {result['evidence_attribution']}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    print(f"\nEvaluation results saved to: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()