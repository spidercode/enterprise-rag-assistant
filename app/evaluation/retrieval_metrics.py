def calculate_recall_at_k(
    retrieved_chunk_ids: list[int],
    relevant_chunk_ids: list[int],
) -> float:
    """
    Calculate Recall@K for a single evaluation question.

    Args:
        retrieved_chunk_ids: Chunk IDs returned by retrieval,
            ranked from most to least relevant.
        relevant_chunk_ids: Ground-truth relevant chunk IDs.

    Returns:
        Recall score between 0.0 and 1.0.

    Raises:
        ValueError: If relevant_chunk_ids is empty.
    """

    if not relevant_chunk_ids:
        raise ValueError("relevant_chunk_ids cannot be empty")

    retrieved = set(retrieved_chunk_ids)
    relevant = set(relevant_chunk_ids)

    relevant_retrieved = retrieved.intersection(relevant)

    return len(relevant_retrieved) / len(relevant)


def calculate_precision_at_k(
    retrieved_chunk_ids: list[int], relevant_chunk_ids: list[int]
) -> float:
    """
    Calculate precision@K for a single evaluation question.

    Uses the actual number of returned chunks as the denominator,
    which handles cases where fewer than K chunks are available.
    """

    if not relevant_chunk_ids:
        raise ValueError("Relevant Chunk IDs cannot be blank")

    if not retrieved_chunk_ids:
        return 0.0

    retrieved = set(retrieved_chunk_ids)
    relevant = set(relevant_chunk_ids)

    relevant_retrieved = retrieved.intersection(relevant)

    return len(relevant_retrieved) / len(retrieved_chunk_ids)


def calculate_reciprocal_rank(
    retrieved_chunk_ids: list[int], relevant_chunk_ids: list[int]
) -> float:
    """
    Calculate reciprocal rank for a single evaluation question.

    Returns reciprocal of the rank of the first relevant chunk.
    returns zero when no relevant chunk is retrieved.
    """

    if not relevant_chunk_ids:
        raise ValueError("Relevant chunk IDs cannot be empty")

    relevant = set(relevant_chunk_ids)

    for rank, chunk_id in enumerate(retrieved_chunk_ids, start=1):
        if chunk_id in relevant:
            return 1.0 / rank

    return 0.0
