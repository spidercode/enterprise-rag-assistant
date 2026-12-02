from unittest.mock import MagicMock

import pytest

from app.evaluation import retrieval_evaluator


def test_load_evaluation_dataset():
    dataset = retrieval_evaluator.load_evaluation_dataset()

    assert len(dataset) == 12
    assert sum(q["should_answer"] for q in dataset) == 10


def test_evaluate_retrieval_rejects_empty_k_values():
    with pytest.raises(ValueError, match="k_values cannot be empty"):
        retrieval_evaluator.evaluate_retrieval([])


def test_evaluate_retrieval_rejects_invalid_k_values():
    with pytest.raises(ValueError, match="positive integer"):
        retrieval_evaluator.evaluate_retrieval([3, 0])


def test_evaluate_retrieval_rejects_boolean_k_values():
    with pytest.raises(ValueError, match="positive integer"):
        retrieval_evaluator.evaluate_retrieval([True])


def test_evaluate_retrieval_returns_expected_structure(monkeypatch):
    fake_questions = [
        {
            "id": "Q01",
            "question": "What is an ESG document?",
            "relevant_chunk_ids": [33],
            "should_answer": True,
        }
    ]

    monkeypatch.setattr(
        retrieval_evaluator,
        "load_evaluation_dataset",
        lambda: fake_questions,
    )

    monkeypatch.setattr(
        retrieval_evaluator,
        "generate_embeddings",
        lambda questions: [[0.1] * 384],
    )

    fake_session = MagicMock()
    fake_session_context = MagicMock()
    fake_session_context.__enter__.return_value = fake_session

    monkeypatch.setattr(
        retrieval_evaluator,
        "SessionLocal",
        lambda: fake_session_context,
    )

    monkeypatch.setattr(
        retrieval_evaluator,
        "search_similar_chunks",
        lambda db, query_embedding, limit: [{"chunk_id": 33}],
    )

    result = retrieval_evaluator.evaluate_retrieval([3])

    assert result["total_questions"] == 1
    assert result["answerable_questions"] == 1
    assert result["unanswerable_questions"] == 0
    assert result["evaluated_questions"] == 1

    assert result["summary"]["recall_at_3"] == 1.0
    assert result["summary"]["precision_at_3"] == 1.0
    assert result["summary"]["mrr_at_3"] == 1.0
