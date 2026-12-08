from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.services.embedding_service import generate_embedding
from app.services.hybrid_search import hybrid_search
from app.services.llm_service import generate_answer
from app.services.reranking_service import rerank_chunks

NO_ANSWER_MESSAGE = "I couldn't find relevant information in the provided documents."


def generate_rag_answer(db: Session, question: str, top_k: int = 5) -> dict:
    """Retrieve relevant document chunks and generate a grounded answer."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")

    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1 or top_k > 20:
        raise ValueError("top_k must be an integer between 1 and 20")

    question = question.strip()

    # 1. Generate embedding for the user's question.
    query_embedding = generate_embedding(question)

    settings = get_settings()

    # 2. Retrieve relevant document chunks.
    if settings.reranker_enabled:
        candidate_chunks = hybrid_search(
            db=db,
            query=question,
            query_embedding=query_embedding,
            limit=20
        )

        retrieved_chunks = rerank_chunks(
            question=question,
            chunks=candidate_chunks,
            top_k=top_k
        )
    else:
        retrieved_chunks = hybrid_search(
            db=db,
            query=question,
            query_embedding=query_embedding,
            limit=top_k
        )



    # 3. Handel cases where no relavant chunk found.
    if not retrieved_chunks:
        return {"answer": NO_ANSWER_MESSAGE, "sources": []}

    # 4. Build context with source labels.
    context_parts = []
    sources = []

    for index, chunk in enumerate(retrieved_chunks, start=1):
        source_label = f"Source {index}"

        context_parts.append(
            f"[{source_label}]\n"
            f"Document: {chunk['filename']}\n"
            f"Chunk index: {chunk['chunk_index']}\n"
            f"Context:\n{chunk['content']}"
        )

        sources.append(
            {
                "source_label": source_label,
                "chunk_id": chunk["chunk_id"],
                "document_id": chunk["document_id"],
                "chunk_index": chunk["chunk_index"],
                "filename": chunk["filename"],
                "similarity_score": chunk["similarity_score"],
            }
        )

    context = "\n\n".join(context_parts)

    # 5. Generate an answer using retrieved document context.
    answer = generate_answer(question=question, context=context)

    # 6. Return answer and source metadata
    return {"answer": answer, "sources": sources}
