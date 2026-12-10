from collections import defaultdict
from pathlib import Path

from sentence_transformers import CrossEncoder

from app.db.session import SessionLocal
from app.evaluation.retrieval_evaluator import (
    apply_retrieval_strategy,
    load_evaluation_dataset,
    retrieve_candidate_lists,
)
from app.evaluation.retrieval_metrics import (
    calculate_recall_at_k,
    calculate_reciprocal_rank,
)
from app.services.embedding_service import generate_embeddings
from app.services.reranking_service import rerank_chunks

DATASET_PATH = (
    Path(__file__).resolve().parents[1]
    / "tests"
    / "evaluation"
    / "datasets"
    / "esg_technology_evaluation_30.json"
)

QUESTION_IDS = None

RERANKER_MODELS = {
    "ms_marco": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "bge": "BAAI/bge-reranker-base",
}

K_VALUES = [3, 5]


def benchmark_reranker(
    model_name: str,
    model: CrossEncoder,
    question: str,
    candidate_chunks: list[dict],
    relevant_chunk_ids: list[int],
) -> dict:
    """Evaluate one reranker against a fixed candidate pool."""

    ranked_chunks = rerank_chunks(
        question=question,
        chunks=candidate_chunks,
        top_k=len(candidate_chunks),
        model=model,
    )

    retrieved_ids = [
        chunk["chunk_id"]
        for chunk in ranked_chunks
    ]

    relevant_ranks = [
        rank
        for rank, chunk in enumerate(ranked_chunks, start=1)
        if chunk["chunk_id"] in relevant_chunk_ids
    ]

    return {
        "model": model_name,
        "recall_at_3": calculate_recall_at_k(
            retrieved_ids[:3],
            relevant_chunk_ids,
        ),
        "recall_at_5": calculate_recall_at_k(
            retrieved_ids[:5],
            relevant_chunk_ids,
        ),
        "mrr_at_5": calculate_reciprocal_rank(
            retrieved_ids[:5],
            relevant_chunk_ids,
        ),
        "retrieved_ids": retrieved_ids,
        "relevant_ranks": relevant_ranks,
    }


def main() -> None:
    dataset = load_evaluation_dataset(DATASET_PATH)

    questions = [
        item
        for item in dataset
        if item["should_answer"]
        and (
            QUESTION_IDS is None
            or item["id"] in QUESTION_IDS
        )
    ]

    models = {
        name: CrossEncoder(model_name)
        for name, model_name in RERANKER_MODELS.items()
    }

    results = []

    with SessionLocal() as db:
        for question_data in questions:
            question = question_data["question"]

            query_embedding = generate_embeddings([question])[0]

            candidate_lists = retrieve_candidate_lists(
                db=db,
                question=question,
                query_embedding=query_embedding,
            )

            semantic_results, full_text_results = candidate_lists

            candidate_chunks = apply_retrieval_strategy(
                semantic_results=semantic_results,
                full_text_results=full_text_results,
                retrieval_strategy="hybrid_1_1",
            )

            for model_name, model in models.items():
                result = benchmark_reranker(
                    model_name=model_name,
                    model=model,
                    question=question,
                    candidate_chunks=candidate_chunks,
                    relevant_chunk_ids=question_data["relevant_chunk_ids"],
                )

                results.append({
                    "question_id": question_data["id"],
                    **result,
                })


    model_results = defaultdict(list)

    for result in results:
        model_results[result["model"]].append(result)

    print("\nAggregate Metrics")
    print("=" * 75)

    for model_name, model_data in model_results.items():
        print(
            f"{model_name} | "
            f"Recall@3: "
            f"{sum(r['recall_at_3'] for r in model_data) / len(model_data):.4f} | "
            f"Recall@5: "
            f"{sum(r['recall_at_5'] for r in model_data) / len(model_data):.4f} | "
            f"MRR@5: "
            f"{sum(r['mrr_at_5'] for r in model_data) / len(model_data):.4f}"
        )

    print("\nReranker Comparison")
    print("=" * 75)

    for result in results:
        print(
            f"{result['question_id']} | "
            f"{result['model']} | "
            f"Recall@3: {result['recall_at_3']:.4f} | "
            f"Recall@5: {result['recall_at_5']:.4f} | "
            f"MRR@5: {result['mrr_at_5']:.4f} | "
            f"Relevant ranks: {result['relevant_ranks']}"
            f"Top 5: {result['retrieved_ids'][:5]} | "
        )


if __name__ == "__main__":
    main()