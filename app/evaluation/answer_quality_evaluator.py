import json
from pathlib import Path

from sqlalchemy.orm import Session

from app.db.session import SessionLocal
from app.evaluation.answer_quality_judge import evaluate_answer_with_judge
from app.evaluation.retrieval_metrics import calculate_precision_at_k
from app.services.rag_service import generate_rag_answer

DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parents[2]
    / "tests"
    / "evaluation"
    / "datasets"
    / "esg_technology_evaluation_30.json"
)


def load_evaluation_dataset(
    dataset_path: Path = DEFAULT_DATASET_PATH,
) -> dict:
    """Load and validate the answer-quality evaluation dataset."""

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {dataset_path}"
        )

    with dataset_path.open(mode="r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, dict) or not dataset:
        raise ValueError("Evaluation dataset must be a non-empty object.")

    questions = dataset.get("questions")

    if not isinstance(questions, list) or not questions:
        raise ValueError(
            "Evaluation dataset must contain a non-empty questions list."
        )

    required_fields = {
        "id",
        "type",
        "should_answer",
        "question",
        "expected_answer",
        "relevant_chunk_ids",
    }

    for index, item in enumerate(questions):
        if not isinstance(item, dict):
            raise ValueError(f"Invalid dataset record at index {index}.")

        missing_fields = required_fields - item.keys()

        if missing_fields:
            raise ValueError(
                f"Record at index {index} is missing fields: "
                f"{sorted(missing_fields)}"
            )

    return dataset

def calculate_context_precision(
    retrieved_chunk_ids: list[int],
    relevant_chunk_ids: list[int],
) -> float:
    """Calculate precision of retrieved context using ground truth chunk IDs."""

    if not retrieved_chunk_ids:
        return 0.0

    if not relevant_chunk_ids:
        return 0.0

    return calculate_precision_at_k(
        retrieved_chunk_ids,
        relevant_chunk_ids,
    )


def calculate_answerability_correctness(
    should_answer: bool,
    answer_status: str,
) -> float:
    """Evaluate whether the RAG system made the correct answerability decision."""

    if not isinstance(should_answer, bool):
        raise ValueError("should_answer must be a boolean")

    if answer_status not in {"answered", "abstained"}:
        raise ValueError("answer_status must be 'answered' or 'abstained'")

    expected_status = "answered" if should_answer else "abstained"

    return float(answer_status == expected_status)


def evaluate_single_question(
    db: Session,
    question_data: dict,
    top_k: int = 5,
) -> dict:
    """Execute one question through the RAG pipeline and evaluate its output."""

    rag_result = generate_rag_answer(
        db=db,
        question=question_data["question"],
        top_k=top_k,
        include_retrieved_context=True
    )

    generated_answer = rag_result["answer"]
    answer_status = rag_result["status"]

    retrieved_chunk_ids = [
        source["chunk_id"]
        for source in rag_result["sources"]
    ]

    retrieved_context = rag_result["retrieved_context"]

    context_precision = calculate_context_precision(
        retrieved_chunk_ids=retrieved_chunk_ids,
        relevant_chunk_ids=question_data["relevant_chunk_ids"],
    )

    answerability_correctness = calculate_answerability_correctness(
        should_answer=question_data["should_answer"],
        answer_status=answer_status,
    )

    judge_result = evaluate_answer_with_judge(
        question=question_data["question"],
        expected_answer=question_data["expected_answer"],
        generated_answer=generated_answer,
        answer_status=answer_status,
        retrieved_context=retrieved_context,
    )

    return {
        "question_id": question_data["id"],
        "question": question_data["question"],
        "expected_answer": question_data["expected_answer"],
        "generated_answer": generated_answer,
        "retrieved_chunk_ids": retrieved_chunk_ids,
        "context_precision": context_precision,
        "answer_status": answer_status,
        "answerability_correctness": answerability_correctness,
        "retrieved_context": retrieved_context,
        "answer_correctness": judge_result["correctness"],
        "faithfulness": judge_result["faithfulness"],
        "evidence_attribution": judge_result["evidence_attribution"],
    }


def evaluate_answer_quality(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    top_k: int = 5,
) -> dict:
    """Evaluate RAG answer quality across the complete evaluation dataset."""

    dataset = load_evaluation_dataset(dataset_path)
    questions = dataset["questions"]

    results = []

    with SessionLocal() as db:
        for question_data in questions:
            result = evaluate_single_question(
                db=db,
                question_data=question_data,
                top_k=top_k,
            )
            results.append(result)

    return {
        "dataset_name": dataset.get("dataset_name"),
        "summary": calculate_answer_quality_summary(results=results),
        "results": results,
    }


def calculate_answer_quality_summary(results: list[dict]) -> dict:
    """Calculate aggregate answer quality metrics."""

    total_questions = len(results)

    answerable_results = [
        result
        for result in results
        if result["expected_answer"] is not None
    ]

    answerability_correctness_rate = (
        sum(result["answerability_correctness"] for result in results)
        / total_questions
        if total_questions
        else 0.0
    )

    average_context_precision = (
        sum(
            result["context_precision"]
            for result in answerable_results
        )
        / len(answerable_results)
        if answerable_results
        else 0.0
    )

    average_answer_correctness = (
        sum(
            result["answer_correctness"]["score"]
            for result in results
        )
        / (3 * total_questions)
        if total_questions
        else 0.0
    )

    average_faithfulness = (
        sum(
            result["faithfulness"]["score"]
            for result in results
        )
        / (3 * total_questions)
        if total_questions
        else 0.0
    )

    average_evidence_attribution = (
        sum(
            result["evidence_attribution"]["score"]
            for result in results
        )
        / (3 * total_questions)
        if total_questions
        else 0.0
    )

    return {
        "total_questions": total_questions,
        "answerable_questions": len(answerable_results),
        "unanswerable_questions": (
            total_questions - len(answerable_results)
        ),
        "average_context_precision": round(
            average_context_precision, 4
        ),
        "answerability_correctness_rate": round(
            answerability_correctness_rate, 4
        ),
        "average_answer_correctness": round(
            average_answer_correctness, 4
        ),
        "average_faithfulness": round(
            average_faithfulness, 4
        ),
        "average_evidence_attribution": round(
            average_evidence_attribution, 4
        ),
    }