from unittest.mock import MagicMock

from app.services.reranking_service import rerank_chunks


def test_rerank_chunks_sorts_by_relevance_score() -> None:
    chunks = [
        {"chunk_id": 1, "content": "Password must contain 8 characters"},
        {"chunk_id": 2, "content": "Employees must use MFA"},
        {"chunk_id": 3, "content": "Password must be changed every 90 days."}
    ]

    mock_model = MagicMock()
    mock_model.predict.return_value = [0.2, 0.9, 0.5]


    results = rerank_chunks(
        question="What is the password policy?",
        chunks=chunks,
        top_k=3,
        model=mock_model)

    assert [chunk["chunk_id"] for chunk in results] == [2,3,1]
    assert [chunk["reranker_score"] for chunk in results] == [0.9, 0.5, 0.2]

    mock_model.predict.assert_called_once_with([
        ("What is the password policy?", chunks[0]["content"]),
        ("What is the password policy?", chunks[1]["content"]),
        ("What is the password policy?", chunks[2]["content"])
    ])