from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.document import Document
from app.models.document_chunk import DocumentChunk


def search_similar_chunks(
        db: Session,
        query_embedding: list[float],
        limit: int = 5) -> list[dict]:

    """
    Retrieve document chunks ranked by cosine similarity.

    Args:
        db: SQLAlchamy database session.
        query_embedding: 384-dimensional query embedding.
        limit: Maximum number of chunks to return.

    Returns:
        ranked document chunks with similarity scores.
    """

    if not isinstance(query_embedding, list):
        raise ValueError("query_embedding must be a list")

    if len(query_embedding) != 384:
        raise ValueError("query_embedding must contain 384 dimensions")

    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit must be a positive integer")

    distance = DocumentChunk.embedding.cosine_distance(query_embedding)

    statement = (
        select(
            DocumentChunk.id.label("chunk_id"),
            DocumentChunk.document_id,
            DocumentChunk.chunk_index,
            DocumentChunk.content,
            Document.filename,
            distance.label("cosine_distance")
        )
        .join(
            Document,
            Document.id == DocumentChunk.document_id
        )
        .where(DocumentChunk.embedding.is_not(None))
        .order_by(distance)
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
            "similarity_score": 1 - result["cosine_distance"]
        }
        for result in results
    ]
