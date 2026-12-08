
from unittest.mock import MagicMock, patch

import pytest

from app.services.hybrid_search import hybrid_search, reciprocal_rank_fusion


def test_rrf_combines_results_from_multiple_ranked_lists():
    semantic_results = [
        {"chunk_id": 1, "content": "Semantic result 1"},
        {"chunk_id": 2, "content": "Semantic result 2"},
    ]

    full_text_results = [
        {"chunk_id": 2, "content": "Full-text result 2"},
        {"chunk_id": 3, "content": "Full-text result 3"},
    ]

    results = reciprocal_rank_fusion(
        [semantic_results, full_text_results]
    )

    assert len(results) == 3
    assert results[0]["chunk_id"] == 2
    assert results[0]["rrf_score"] == pytest.approx(
        1 / 62 + 1 / 61
    )


def test_rrf_preserves_original_result_fields():
    results = reciprocal_rank_fusion([
        [{"chunk_id": 10, "content": "Example", "filename": "report.pdf"}]
    ])

    assert results[0]["content"] == "Example"
    assert results[0]["filename"] == "report.pdf"
    assert results[0]["rrf_score"] == pytest.approx(1 / 61)


def test_rrf_returns_results_in_descending_score_order():
    ranked_lists = [
        [
            {"chunk_id": 1, "content": "First"},
            {"chunk_id": 2, "content": "Second"},
        ],
        [
            {"chunk_id": 2, "content": "Second"},
            {"chunk_id": 1, "content": "First"},
        ],
    ]

    results = reciprocal_rank_fusion(ranked_lists)

    assert results[0]["rrf_score"] == results[1]["rrf_score"]


def test_rrf_handles_empty_ranked_lists():
    assert reciprocal_rank_fusion([[], []]) == []


@pytest.mark.parametrize("invalid_k", [0, -1, True, 1.5])
def test_rrf_rejects_invalid_k(invalid_k):
    with pytest.raises(ValueError, match="k must be a positive integer"):
        reciprocal_rank_fusion([], k=invalid_k)


@patch("app.services.hybrid_search.search_full_text")
@patch("app.services.hybrid_search.search_similar_chunks")
def test_hybrid_search_combines_semantic_and_full_text_results(
    mock_semantic_search,
    mock_full_text_search,
):
    mock_semantic_search.return_value = [
        {"chunk_id": 1, "content": "Semantic result"},
        {"chunk_id": 2, "content": "Shared result"},
    ]

    mock_full_text_search.return_value = [
        {"chunk_id": 2, "content": "Shared result"},
        {"chunk_id": 3, "content": "Full-text result"},
    ]

    db = MagicMock()
    embedding = [0.1] * 384

    results = hybrid_search(
        db=db,
        query="password security",
        query_embedding=embedding,
        limit=5,
    )

    assert len(results) == 3
    assert results[0]["chunk_id"] == 2

    mock_semantic_search.assert_called_once_with(
        db=db,
        query_embedding=embedding,
        limit=20,
    )

    mock_full_text_search.assert_called_once_with(
        db=db,
        query="password security",
        limit=20,
    )


@patch("app.services.hybrid_search.search_full_text")
@patch("app.services.hybrid_search.search_similar_chunks")
def test_hybrid_search_respects_result_limit(
    mock_semantic_search,
    mock_full_text_search,
):
    mock_semantic_search.return_value = [
        {"chunk_id": 1, "content": "First"},
        {"chunk_id": 2, "content": "Second"},
    ]

    mock_full_text_search.return_value = [
        {"chunk_id": 3, "content": "Third"},
        {"chunk_id": 4, "content": "Fourth"},
    ]

    results = hybrid_search(
        db=MagicMock(),
        query="security",
        query_embedding=[0.1] * 384,
        limit=2,
    )

    assert len(results) == 2
