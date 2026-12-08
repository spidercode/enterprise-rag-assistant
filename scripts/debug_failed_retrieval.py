from sqlalchemy import func, select

from app.db.session import SessionLocal
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.services.embedding_service import generate_embedding
from app.services.full_text_search import search_full_text
from app.services.hybrid_search import hybrid_search
from app.services.semantic_search import search_similar_chunks

QUESTIONS = {
    "ET13": (
        "What example does the report use to illustrate how supply-chain "
        "transparency can help trace environmental impacts?"
    ),
    "ET18": (
        "How can IoT location and status data help reduce environmental harm?"
    ),
    "ET26": (
        "Based on the report, why would it be misleading to evaluate a "
        "technology's environmental impact using efficiency per device "
        "or per unit alone?"
    ),
    "et28_query":(
         "How can technology contribute to both the social and "
        "governance dimensions of ESG in workforce management?"
    )
}


def main():
    with SessionLocal() as db:
        debug_keyword_search(db)
        for question_id, question in QUESTIONS.items():
            print(f"\n{'=' * 80}")
            print(f"{question_id}: {question}")
            print(f"\n{'=' * 80}")

            embedding = generate_embedding(question)

            semantic = search_similar_chunks(
                db=db,
                query_embedding=embedding,
                limit=20
            )

            full_text = search_full_text(
                db=db,
                query=question,
                limit=20
            )

            experiments = {
                "BASELINE (1:1)": [1.0, 1.0],
                "SEMANTIC WEIGHTED (2:1)": [2.0, 1.0],
                "FULL TEXT WEIGHTED (1:2)": [1.0, 2.0],
            }

            for experiment_name, weights in experiments.items():
                results = weighted_reciprocal_rank_fusion(
                    ranked_lists=[semantic, full_text],
                    weights=weights,
                    k=60,
                )[:20]

                print(f"\n--- {experiment_name} ---")

                for rank, result in enumerate(results, start=1):
                    print(
                        f"Rank: {rank} | "
                        f"Chunk: {result['chunk_id']} | "
                        f"RRF: {result['rrf_score']:.6f}"
                    )

            hybrid = hybrid_search(
                db=db,
                query=question,
                query_embedding=embedding,
                limit=20
            )

            for strategy, results in [
                ("SEMANTIC", semantic),
                ("FULL TEXT", full_text),
                ("HYBRID", hybrid)
            ]:
                print(f"\n--- {strategy} ---")

                for rank, result in enumerate(results, start=1):
                    print(
                        f"Rank: {rank} | "
                        f"Chunk: {result['chunk_id']} | "
                        f"Filename: {result['filename']}"
                    )

                    if "similarity_score" in result:
                        print(
                            f"Similarity: "
                            f"{result['similarity_score']:.4f}"
                        )

                    if "text_score" in result:
                        print(
                            f"Text score: {result['text_score']:.4f}"
                        )

                    if "rrf_score" in result:
                        print(
                            f"RRF score: {result['rrf_score']:.6f}"
                        )

def debug_keyword_search(db):
    test_queries = {
        "ET13": "cobalt electric vehicle batteries",
        "ET18-1": "IoT",
        "ET18-2": "location",
        "ET18-3": "vehicle",
        "ET18-4": "emissions",
        "ET18-5": "spoilage",
        "ET18-6": "telemetry",
        "ET18-7": "predictive maintenance",
        "ET18-8": "commercial vehicles",
        "ET18-OR": "location OR vehicle OR emissions OR spoilage",
        "ET26": "5G per tower efficiency carbon emissions",
        "et28_query": (
                    "How can technology contribute to both the social and "
                    "governance dimensions of ESG in workforce management?"
                )
    }

    for question_id, query in test_queries.items():
        print(f"\n{question_id}: {query}")

        results = search_full_text(
            db=db,
            query=query,
            limit=10,
        )

        if not results:
            print("No results found.")
            continue

        for rank, result in enumerate(results, start=1):
            print(
                f"Rank: {rank} | "
                f"Chunk: {result['chunk_id']} | "
                f"Score: {result['text_score']:.6f}"
            )

def debug_or_search(db, query: str, limit: int = 10) -> list[dict]:
    search_query = func.to_tsquery("english", query)

    rank = func.ts_rank_cd(
        DocumentChunk.search_vector,
        search_query,
    )

    statement = (
        select(
            DocumentChunk.id.label("chunk_id"),
            rank.label("text_score"),
        )
        .join(
            Document,
            Document.id == DocumentChunk.document_id,
        )
        .where(
            DocumentChunk.search_vector.bool_op("@@")(
                search_query
            )
        )
        .order_by(rank.desc())
        .limit(limit)
    )

    results = db.execute(statement).mappings().all()

    return [
        {
            "chunk_id": result["chunk_id"],
            "text_score": float(result["text_score"]),
        }
        for result in results
    ]

def weighted_reciprocal_rank_fusion(
    ranked_lists: list[list[dict]],
    weights: list[float],
    k: int = 60
) -> list[dict]:
    if len(ranked_lists) != len(weights):
        raise ValueError("Each ranked list must have a corresponding weight")

    if any(weight < 0 for weight in weights):
        raise ValueError("Weights cannot be negative")

    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer")

    fused_results: dict[int, dict] = {}

    for ranked_list, weight in zip(ranked_lists, weights):
        for rank, result in enumerate(ranked_list, start=1):
            chunk_id = result["chunk_id"]

            if chunk_id not in fused_results:
                fused_results[chunk_id] = {
                    **result,
                    "rrf_score": 0.0
                }

            fused_results[chunk_id]["rrf_score"] += (weight / (k + rank))

    return sorted(
        fused_results.values(),
        key=lambda result: result["rrf_score"],
        reverse=True
    )



if __name__ == "__main__":
    main()