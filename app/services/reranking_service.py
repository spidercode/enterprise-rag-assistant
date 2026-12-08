
from functools import lru_cache

from sentence_transformers import CrossEncoder

from app.core.config import get_settings


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    """Load and cache the cross-encoder model"""

    settings = get_settings()
    return CrossEncoder(settings.reranker_model)


def rerank_chunks(
        question: str,
        chunks: list[dict],
        top_k: int = 5,
        model: CrossEncoder | None = None
) -> list[dict]:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")

    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")

    if not chunks:
        return []

    reranker = model or get_reranker()

    pairs = [
        (question, chunk["content"])
        for chunk in chunks
    ]

    scores = reranker.predict(pairs)

    ranked_chunks = []

    for chunk, score in zip(chunks, scores, strict=True):
        ranked_chunks.append({
            **chunk,
            "reranker_score": float(score)
        })

    ranked_chunks.sort(key=lambda chunk: chunk["reranker_score"],
                       reverse=True)

    return ranked_chunks[:top_k]
