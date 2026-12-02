import pytest

from app.evaluation.retrieval_metrics import (
    calculate_precision_at_k,
    calculate_recall_at_k,
    calculate_reciprocal_rank,
)


def test_recall_at_k_returns_one_when_all_relevant_chunks_are_retrieved():
    retrieved = [33, 34, 35]
    relevant = [33, 34]

    result = calculate_recall_at_k(retrieved, relevant)

    assert result == 1.0


def test_recall_at_k_returns_half_when_half_relevant_chunks_are_retrieved():
    retrieved = [33, 35, 36]
    relevant = [33, 34]

    result = calculate_recall_at_k(retrieved, relevant)

    assert result == 0.5


def test_recall_at_k_returns_zero_when_no_relevant_chunks_are_retrieved():
    retrieved = [35, 36, 37]
    relevant = [33, 34]

    result = calculate_recall_at_k(retrieved, relevant)

    assert result == 0.0


def test_recall_at_k_does_not_count_duplicate_retrieved_chunks():
    retrieved = [33, 33, 34]
    relevant = [33, 34]

    result = calculate_recall_at_k(retrieved, relevant)

    assert result == 1.0


def test_recall_at_k_rejects_empty_relevant_chunks():
    with pytest.raises(ValueError, match="relevant_chunk_ids cannot be empty"):
        calculate_recall_at_k([33, 34], [])


def test_precision_at_k_returns_one_when_all_retrieved_chunks_are_relevant():
    assert calculate_precision_at_k([33, 34], [33, 34]) == 1.0


def test_precision_at_k_returns_half_when_half_are_relevant():
    assert calculate_precision_at_k([33, 35, 36, 34], [33, 34]) == 0.5


def test_precision_at_k_returns_zero_when_no_chunks_are_relevant():
    assert calculate_precision_at_k([35, 36], [33, 34]) == 0.0


def test_precision_at_k_returns_zero_for_empty_retrieval():
    assert calculate_precision_at_k([], [33, 34]) == 0.0


def test_reciprocal_rank_returns_one_when_first_result_is_relevant():
    assert calculate_reciprocal_rank([33, 35, 34], [33, 34]) == 1.0


def test_reciprocal_rank_returns_half_when_first_relevant_is_second():
    assert calculate_reciprocal_rank([35, 33, 34], [33, 34]) == 0.5


def test_reciprocal_rank_returns_zero_when_no_relevant_chunk_is_retrieved():
    assert calculate_reciprocal_rank([35, 36], [33, 34]) == 0.0


def test_reciprocal_rank_returns_zero_for_empty_retrieval():
    assert calculate_reciprocal_rank([], [33, 34]) == 0.0
