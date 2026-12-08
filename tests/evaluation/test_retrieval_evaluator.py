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
        lambda texts: [[0.1] * 384 for _ in texts],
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

    monkeypatch.setattr(
        retrieval_evaluator,
        "search_full_text",
        lambda db, query, limit: [],
    )

    result = retrieval_evaluator.evaluate_retrieval([3])

    assert result["total_questions"] == 1
    assert result["answerable_questions"] == 1
    assert result["unanswerable_questions"] == 0
    assert result["evaluated_questions"] == 1

    assert result["summary"]["recall_at_3"] == 1.0
    assert result["summary"]["precision_at_3"] == 1.0
    assert result["summary"]["mrr_at_3"] == 1.0



def test_evaluate_retrieval_applies_reranking(monkeypatch):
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
        lambda texts: [[0.1] * 384 for _ in texts],
    )

    fake_session = MagicMock()
    fake_session_context = MagicMock()
    fake_session_context.__enter__.return_value = fake_session

    monkeypatch.setattr(
        retrieval_evaluator,
        "SessionLocal",
        lambda: fake_session_context,
    )

    semantic_chunks = [
        {"chunk_id": 34, "content": "Irrelevant content"},
        {"chunk_id": 33, "content": "Relevant ESG content"},
    ]

    monkeypatch.setattr(
        retrieval_evaluator,
        "search_similar_chunks",
        lambda db, query_embedding, limit: semantic_chunks,
    )

    monkeypatch.setattr(
        retrieval_evaluator,
        "search_full_text",
        lambda db, query, limit: [],
    )

    reranker_called = {}

    def fake_rerank_chunks(question, chunks, top_k):
        reranker_called["question"] = question
        reranker_called["chunk_ids"] = [
            chunk["chunk_id"] for chunk in chunks
        ]
        reranker_called["top_k"] = top_k

        return [chunks[1], chunks[0]][:top_k]

    monkeypatch.setattr(
        retrieval_evaluator,
        "rerank_chunks",
        fake_rerank_chunks,
    )

    result = retrieval_evaluator.evaluate_retrieval(
        k_values=[1, 2],
        retrieval_strategy="hybrid_1_1_reranked",
    )

    question_result = result["results"][0]

    assert reranker_called["question"] == "What is an ESG document?"
    assert reranker_called["chunk_ids"] == [34, 33]
    assert reranker_called["top_k"] == 2

    assert question_result["retrieved_chunk_ids"]["top_1"] == [33]
    assert question_result["retrieved_chunk_ids"]["top_2"] == [33, 34]

    assert question_result["metrics"]["recall_at_1"] == 1.0
    assert question_result["metrics"]["precision_at_1"] == 1.0
    assert question_result["metrics"]["reciprocal_rank_at_2"] == 1.0


@pytest.mark.parametrize(
    "strategy",
    ["semantic", "hybrid_1_1", "hybrid_2_1", "hybrid_1_2"],
)
def test_evaluate_retrieval_skips_reranking_for_other_strategies(
    monkeypatch,
    strategy,
):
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
        lambda texts: [[0.1] * 384 for _ in texts],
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
        lambda db, query_embedding, limit: [
            {"chunk_id": 33, "content": "ESG content"}
        ],
    )

    monkeypatch.setattr(
        retrieval_evaluator,
        "search_full_text",
        lambda db, query, limit: [],
    )

    reranker_mock = MagicMock()

    monkeypatch.setattr(
        retrieval_evaluator,
        "rerank_chunks",
        reranker_mock,
    )

    retrieval_evaluator.evaluate_retrieval(
        k_values=[1],
        retrieval_strategy=strategy,
    )

    reranker_mock.assert_not_called()

def test_calculate_candidate_recall():
    semantic_results = [
        {"chunk_id": 1},
        {"chunk_id": 2},
        {"chunk_id": 3},
    ]

    full_text_results = [
        {"chunk_id": 2},
        {"chunk_id": 4},
        {"chunk_id": 5},
    ]

    relevant_chunk_ids = [1, 2, 4, 6]

    result = retrieval_evaluator.calculate_candidate_recall(
        semantic_results=semantic_results,
        full_text_results=full_text_results,
        relevant_chunk_ids=relevant_chunk_ids,
    )

    assert result["semantic_recall_at_20"] == 0.5
    assert result["full_text_recall_at_20"] == 0.5
    assert result["union_recall_at_40"] == 0.75