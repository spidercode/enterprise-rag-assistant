

from sqlalchemy.orm import Session

from app.services.full_text_search import search_full_text
from app.services.semantic_search import search_similar_chunks


def reciprocal_rank_fusion(
     ranked_lists: list[list[dict]],
     k: int = 60,
) -> list[dict]:
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer")

    fused_results: dict[int, dict] = {}

    for ranked_list in ranked_lists:
        for rank, result in enumerate(ranked_list, start=1):
            chunk_id = result["chunk_id"]

            if chunk_id not in fused_results:
                fused_results[chunk_id] = {
                    **result,
                    "rrf_score": 0.0,
                }

            fused_results[chunk_id]["rrf_score"] += 1/(k + rank)

    return sorted(
        fused_results.values(),
        key = lambda result: result["rrf_score"],
        reverse=True
    )


def hybrid_search(
        db: Session,
        query: str,
        query_embedding: list[float],
        limit:int = 5,
        rrf_k: int = 60
    ) -> list[dict]:

    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")

    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit must be a positive integer")

    candidate_limit = max(limit, 20)

    semantic_results = search_similar_chunks(
        db=db,
        query_embedding=query_embedding,
        limit=candidate_limit)

    full_text_result = search_full_text(
        db=db,
        query=query,
        limit=candidate_limit
    )

    fused_results = reciprocal_rank_fusion(
        ranked_lists=[semantic_results, full_text_result],
        k=rrf_k
    )

    return fused_results[:limit]