


from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.services.search_query_utils import extract_search_keywords


def _execute_search(
        db: Session,
        search_query,
        limit: int,
) -> list[dict]:
    """execute postgreSQL full text search"""

    rank = func.ts_rank_cd(
            DocumentChunk.search_vector,
            search_query,
        )

    statement = (
        select(
            DocumentChunk.id.label("chunk_id"),
            DocumentChunk.document_id,
            DocumentChunk.chunk_index,
            DocumentChunk.content,
            Document.filename,
            rank.label("text_score")
        )
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(
            DocumentChunk.search_vector.bool_op("@@")(search_query)
        )
        .order_by(rank.desc())
        .limit(limit)
    )

    results = db.execute(statement).mappings().all()

    return [
        {
            "chunk_id": result["chunk_id"],
            "document_id": result["document_id"],
            "chunk_index": result["chunk_index"],
            "content": result["content"],
            "filename": result["filename"],
            "text_score": float(result["text_score"]),
        }
        for result in results
    ]


def search_full_text(
    db: Session,
    query: str,
    limit: int = 5,
) -> list[dict]:
    """
    Retrieve document chunks using PostgreSQL full-text search.

    First attempts strict natural-language search. If no results
    are found, retries using an OR-based keyword query.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")

    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit must be a positive integer")

    # Attempt 1: strict natural-language search.
    strict_query = func.websearch_to_tsquery("english", query)

    results = _execute_search(
        db=db,
        search_query=strict_query,
        limit=limit,
    )

    if results:
        return results

    # Attempt 2: OR-based keyword fallback.
    keywords = extract_search_keywords(query)

    if not keywords:
        return []

    fallback_query_text = " OR ".join(keywords)
    fallback_query = func.websearch_to_tsquery(
        "english",
        fallback_query_text,
    )

    return _execute_search(
        db=db,
        search_query=fallback_query,
        limit=limit,
    )
