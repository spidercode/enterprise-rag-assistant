
import json
from pathlib import Path

from sqlalchemy.orm import Session

from app.db.session import SessionLocal
from app.evaluation.retrieval_metrics import (
    calculate_precision_at_k,
    calculate_recall_at_k,
    calculate_reciprocal_rank,
)
from app.services.embedding_service import generate_embeddings
from app.services.full_text_search import search_full_text
from app.services.hybrid_search import reciprocal_rank_fusion
from app.services.reranking_service import rerank_chunks
from app.services.semantic_search import search_similar_chunks

DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parents[2]
    / "tests"
    / "evaluation"
    / "datasets"
    / "esg_evaluation.json"
)

RETRIEVAL_STRATEGIES = (
    "semantic",
    "hybrid_1_1",
    "hybrid_2_1",
    "hybrid_1_2",
    "hybrid_1_1_reranked"
)

CANDIDATE_LIMIT = 20
RRF_K = 60


def load_evaluation_dataset(dataset_path: Path | None = None) -> list[dict]:
    """Load evaluation questions from the JSON dataset."""

    path = dataset_path or DEFAULT_DATASET_PATH

    with path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    return dataset["questions"] if isinstance(dataset, dict) else dataset


def weighted_reciprocal_rank_fusion(
    ranked_lists: list[list[dict]],
    weights: list[float],
    k: int = RRF_K,
) -> list[dict]:
    """Combine ranked lists using weighted Reciprocal Rank Fusion."""

    if not ranked_lists:
        raise ValueError("ranked_lists cannot be empty")

    if len(ranked_lists) != len(weights):
        raise ValueError("Each ranked list must have a corresponding weight")

    if any(
        isinstance(weight, bool)
        or not isinstance(weight, (int, float))
        or weight <= 0
        for weight in weights
    ):
        raise ValueError("Every weight must be a positive number")

    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")

    fused_results: dict[int, dict] = {}

    for ranked_list, weight in zip(ranked_lists, weights, strict=True):
        for rank, result in enumerate(ranked_list, start=1):
            chunk_id = result["chunk_id"]

            if chunk_id not in fused_results:
                fused_results[chunk_id] = {
                    **result,
                    "rrf_score": 0.0,
                }

            fused_results[chunk_id]["rrf_score"] += (
                weight / (k + rank)
            )

    return sorted(
        fused_results.values(),
        key=lambda result: result["rrf_score"],
        reverse=True,
    )


def retrieve_candidate_lists(
    db: Session,
    question: str,
    query_embedding: list[float],
) -> tuple[list[dict], list[dict]]:
    """Retrieve semantic and full-text candidates once per question."""

    semantic_results = search_similar_chunks(
        db=db,
        query_embedding=query_embedding,
        limit=CANDIDATE_LIMIT,
    )

    full_text_results = search_full_text(
        db=db,
        query=question,
        limit=CANDIDATE_LIMIT,
    )

    return semantic_results, full_text_results


def analyze_relevant_chunk_ranks(
    semantic_results: list[dict],
    full_text_results: list[dict],
    relevant_chunk_ids: list[int],
    k: int = RRF_K,
) -> list[dict]:
    """Report source ranks and standard RRF scores for relevant chunks."""

    semantic_ranks = {
        result["chunk_id"]: rank
        for rank, result in enumerate(semantic_results, start=1)
    }

    full_text_ranks = {
        result["chunk_id"]: rank
        for rank, result in enumerate(full_text_results, start=1)
    }

    diagnostics = []

    for chunk_id in relevant_chunk_ids:
        semantic_rank = semantic_ranks.get(chunk_id)
        full_text_rank = full_text_ranks.get(chunk_id)

        rrf_score = 0.0

        if semantic_rank is not None:
            rrf_score += 1 / (k + semantic_rank)

        if full_text_rank is not None:
            rrf_score += 1 / (k + full_text_rank)

        diagnostics.append({
            "chunk_id": chunk_id,
            "semantic_rank": semantic_rank,
            "full_text_rank": full_text_rank,
            "rrf_score": round(rrf_score, 8),
        })

    return diagnostics

def apply_retrieval_strategy(
    semantic_results: list[dict],
    full_text_results: list[dict],
    retrieval_strategy: str,
) -> list[dict]:
    """Apply the selected retrieval strategy to candidate lists."""

    if retrieval_strategy == "semantic":
        return semantic_results

    ranked_lists = [semantic_results, full_text_results]

    if retrieval_strategy == "hybrid_1_1":
        return reciprocal_rank_fusion(
            ranked_lists,
            k=RRF_K,
        )

    if retrieval_strategy == "hybrid_2_1":
        return weighted_reciprocal_rank_fusion(
            ranked_lists,
            weights=[2, 1],
            k=RRF_K,
        )

    if retrieval_strategy == "hybrid_1_2":
        return weighted_reciprocal_rank_fusion(
            ranked_lists,
            weights=[1, 2],
            k=RRF_K,
        )

    if retrieval_strategy == "hybrid_1_1_reranked":
        return reciprocal_rank_fusion(
            ranked_lists,
            k=RRF_K,
        )

    raise ValueError(
        f"Unsupported retrieval strategy: {retrieval_strategy}"
    )


def evaluate_retrieval(
    k_values: list[int] | None = None,
    dataset_path: Path | None = None,
    retrieval_strategy: str = "semantic",
) -> dict:
    """Evaluate retrieval performance using Recall, Precision, and MRR."""

    if k_values is None:
        k_values = [3, 5]

    if not k_values:
        raise ValueError("k_values cannot be empty")

    if any(
        isinstance(k, bool) or not isinstance(k, int) or k <= 0
        for k in k_values
    ):
        raise ValueError("Every k value must be a positive integer")

    if retrieval_strategy not in RETRIEVAL_STRATEGIES:
        raise ValueError(
            f"retrieval_strategy must be one of {RETRIEVAL_STRATEGIES}"
        )

    if dataset_path is None:
        dataset = load_evaluation_dataset()
    else:
        dataset = load_evaluation_dataset(dataset_path)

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
            answerable_questions,
            embeddings,
            strict=True,
        ):
            semantic_results, full_text_results = retrieve_candidate_lists(
                db=db,
                question=question["question"],
                query_embedding=query_embedding,
            )

            ranked_results = apply_retrieval_strategy(
                semantic_results=semantic_results,
                full_text_results=full_text_results,
                retrieval_strategy=retrieval_strategy,
            )

            if retrieval_strategy == "hybrid_1_1_reranked":
                ranked_results = rerank_chunks(
                    question=question["question"],
                    chunks=ranked_results,
                    top_k=len(ranked_results),
                )

            question_result = {
                "question_id": question["id"],
                "question": question["question"],
                "semantic_candidate_chunk_ids": [
                    chunk["chunk_id"] for chunk in semantic_results
                ],
                "full_text_candidate_chunk_ids": [
                    chunk["chunk_id"] for chunk in full_text_results
                ],
                "relevant_chunk_diagnostics": analyze_relevant_chunk_ranks(
                    semantic_results=semantic_results,
                    full_text_results=full_text_results,
                    relevant_chunk_ids=question["relevant_chunk_ids"],
                ),
                "retrieved_chunk_ids": {},
                "metrics": {},
            }

            question_result["candidate_recall"] = calculate_candidate_recall(
                semantic_results=semantic_results,
                full_text_results=full_text_results,
                relevant_chunk_ids=question["relevant_chunk_ids"],
            )

            relevant_ids = question["relevant_chunk_ids"]

            for k in k_values:
                retrieved_chunks = ranked_results[:k]

                retrieved_ids = [
                    chunk["chunk_id"] for chunk in retrieved_chunks
                ]

                question_result["retrieved_chunk_ids"][f"top_{k}"] = (
                    retrieved_ids
                )

                question_result["metrics"][f"recall_at_{k}"] = (
                    calculate_recall_at_k(
                        retrieved_chunk_ids=retrieved_ids,
                        relevant_chunk_ids=relevant_ids,
                    )
                )

                question_result["metrics"][f"precision_at_{k}"] = (
                    calculate_precision_at_k(
                        retrieved_chunk_ids=retrieved_ids,
                        relevant_chunk_ids=relevant_ids,
                    )
                )

            max_k = max(k_values)
            max_k_ids = [
                chunk["chunk_id"]
                for chunk in ranked_results[:max_k]
            ]

            question_result["metrics"][
                f"reciprocal_rank_at_{max_k}"
            ] = calculate_reciprocal_rank(
                retrieved_chunk_ids=max_k_ids,
                relevant_chunk_ids=relevant_ids,
            )

            results.append(question_result)

    summary = {}

    for k in k_values:
        for metric_name in ("recall", "precision"):
            metric = f"{metric_name}_at_{k}"

            average = sum(
                result["metrics"][metric] for result in results
            ) / len(results)

            summary[metric] = round(average, 4)

    mrr_metric = f"reciprocal_rank_at_{max(k_values)}"

    summary[f"mrr_at_{max(k_values)}"] = round(
        sum(
            result["metrics"][mrr_metric] for result in results
        ) / len(results),
        4,
    )

    candidate_recall_summary = {
        metric: round(
            sum(
                result["candidate_recall"][metric]
                for result in results
            ) / len(results),
            4,
        )
        for metric in (
            "semantic_recall_at_20",
            "full_text_recall_at_20",
            "union_recall_at_40",
        )
    }

    return {
        "total_questions": len(dataset),
        "answerable_questions": len(answerable_questions),
        "unanswerable_questions": len(dataset) - len(answerable_questions),
        "evaluated_questions": len(results),
        "summary": summary,
        "results": results,
        "retrieval_strategy": retrieval_strategy,
        "candidate_recall_summary": candidate_recall_summary,
    }


def calculate_candidate_recall(
    semantic_results: list[dict],
    full_text_results: list[dict],
    relevant_chunk_ids: list[int],
) -> dict:
    """Calculate recall across individual and combined candidate lists."""

    semantic_ids = [
        chunk["chunk_id"] for chunk in semantic_results
    ]

    full_text_ids = [
        chunk["chunk_id"] for chunk in full_text_results
    ]

    union_ids = list(dict.fromkeys(
        semantic_ids + full_text_ids
    ))

    return {
        "semantic_recall_at_20": calculate_recall_at_k(
            retrieved_chunk_ids=semantic_ids,
            relevant_chunk_ids=relevant_chunk_ids,
        ),
        "full_text_recall_at_20": calculate_recall_at_k(
            retrieved_chunk_ids=full_text_ids,
            relevant_chunk_ids=relevant_chunk_ids,
        ),
        "union_recall_at_40": calculate_recall_at_k(
            retrieved_chunk_ids=union_ids,
            relevant_chunk_ids=relevant_chunk_ids,
        ),
    }