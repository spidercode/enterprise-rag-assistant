from sqlalchemy.orm import Session

from app.models.document_chunk import DocumentChunk


def save_document_chunks(db: Session,
                         document_id: int,
                         chunks: list[str],
                         embeddings: list[list[float]]) -> int:
    """
        Save chunks along with index into Document_Chunks

        Reuturns:
             number of chunks saved

        Raises:
            ValueError: If the document ID or chunk content is invalid.
            SQLAlchemyError: If the database operation fails.
    """

    if isinstance(document_id, bool) or not isinstance(document_id, int):
        raise ValueError("document_id must be an integer")

    if document_id <= 0:
        raise ValueError("document_id must be a positive integer")

    if not isinstance(chunks, list):
        raise ValueError("chunks must be a list of strings")

    if any(not isinstance(chunk, str) or not chunk.strip() for chunk in chunks):
        raise ValueError("Every chunk must be a non empty string")


    if not isinstance(embeddings, list):
        raise ValueError("embedding must be a list")

    if len(chunks) != len(embeddings):
        raise ValueError("Number of chunks and embeddings must match")

    if not chunks:
        return 0

    for embedding in embeddings:
        if not isinstance(embeddings, list) or len(embedding) != 384:
            raise ValueError("Every embedding must contain 384 dimensions")

    chunk_records = [
        DocumentChunk(
            document_id=document_id,
            chunk_index=index,
            content=chunk,
            embedding=embedding
            ) for index, (chunk, embedding) in enumerate(zip(chunks, embeddings))
    ]


    db.add_all(chunk_records)
    db.flush()

    return len(chunk_records)
