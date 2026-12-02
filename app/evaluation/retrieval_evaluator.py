import json
from pathlib import Path

from app.db.session import SessionLocal
from app.evaluation.retrieval_metrics import (
    calculate_precision_at_k,
    calculate_recall_at_k,
    calculate_reciprocal_rank,
)
from app.services.embedding_service import generate_embeddings
from app.services.semantic_search import search_similar_chunks

DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parents[2]
    / "tests"
    / "evaluation"
    / "datasets"
    / "esg_evaluation.json"
)


def load_evaluation_dataset(dataset_path: Path | None = None) -> list[dict]:
    """Load evaluation questions from the JSON dataset."""

    path = dataset_path or DEFAULT_DATASET_PATH

    with path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    return dataset["questions"] if isinstance(dataset, dict) else dataset


def evaluate_retrieval(
    k_values: list[int] | None = None,
    dataset_path: Path | None = None,
) -> dict:
    """
    Evaluate semantic retrieval using Recall@K

    Unanswered questions are exlcuded from Recall calculations.
    """

    if k_values is None:
        k_values = [3, 5]

    if not k_values:
        raise ValueError("k_values cannot be empty")

    if any(isinstance(k, bool) or not isinstance(k, int) or k <= 0 for k in k_values):
        raise ValueError("Every k value must be a positive integer")

    dataset = (load_evaluation_dataset(dataset_path)
               if dataset_path is not None
               else load_evaluation_dataset())

    answerable_questions = [
        question for question in dataset if question["should_answer"]
    ]

    if not answerable_questions:
        raise ValueError("Dataset contains no answerable questions")

    embeddings = generate_embeddings(
        [question["question"] for question in answerable_questions]
    )

    results = []

    with SessionLocal() as db:
        for question, query_embedding in zip(
            answerable_questions, embeddings, strict=True
        ):
            question_result = {
                "question_id": question["id"],
                "question": question["question"],
                "retrieved_chunk_ids": {},
                "metrics": {},
            }

            for k in k_values:
                retrieved_chunks = search_similar_chunks(db, query_embedding, limit=k)
                retrieved_ids = [chunk["chunk_id"] for chunk in retrieved_chunks]
                relevant_ids = question["relevant_chunk_ids"]
                recall = calculate_recall_at_k(
                    retrieved_chunk_ids=retrieved_ids,
                    relevant_chunk_ids=question["relevant_chunk_ids"],
                )

                precision = calculate_precision_at_k(
                    retrieved_chunk_ids=retrieved_ids,
                    relevant_chunk_ids=question["relevant_chunk_ids"],
                )

                question_result["retrieved_chunk_ids"][f"top_{k}"] = retrieved_ids
                question_result["metrics"][f"recall_at_{k}"] = recall
                question_result["metrics"][f"precision_at_{k}"] = precision

                if k == max(k_values):
                    question_result["metrics"][f"reciprocal_rank_at_{k}"] = (
                        calculate_reciprocal_rank(
                            retrieved_chunk_ids=retrieved_ids,
                            relevant_chunk_ids=relevant_ids,
                        )
                    )

            results.append(question_result)

    summary = {}

    for k in k_values:
        for metric_name in ("recall", "precision"):
            metric = f"{metric_name}_at_{k}"

            average = sum(result["metrics"][metric] for result in results) / len(
                results
            )

            summary[metric] = round(average, 4)

    mrr_metric = f"reciprocal_rank_at_{max(k_values)}"

    summary[f"mrr_at_{max(k_values)}"] = round(
        sum(result["metrics"][mrr_metric] for result in results) / len(results),
        4,
    )

    return {
        "total_questions": len(dataset),
        "answerable_questions": len(answerable_questions),
        "unanswerable_questions": len(dataset) - len(answerable_questions),
        "evaluated_questions": len(results),
        "summary": summary,
        "results": results,
    }
