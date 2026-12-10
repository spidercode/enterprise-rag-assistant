from unittest.mock import MagicMock

import pytest

from app.services import rag_service


@pytest.fixture
def mock_rag_dependencies(monkeypatch):
    mock_embedding = MagicMock(return_value=[0.1] * 384)

    mock_chunks = [
        {
            "chunk_id": 101,
            "document_id": 1,
            "chunk_index": 2,
            "content": "Employees must change passwords every 90 days.",
            "filename": "security-policy.pdf",
            "similarity_score": 0.89,
        },
        {
            "chunk_id": 102,
            "document_id": 2,
            "chunk_index": 4,
            "content": "Password updates are required every three months.",
            "filename": "employee-handbook.pdf",
            "similarity_score": 0.82,
        },
    ]

    mock_search = MagicMock(return_value=mock_chunks)

    mock_settings = MagicMock()
    mock_settings.reranker_enabled = True
    mock_reranker = MagicMock(
            side_effect=lambda question, chunks, top_k: chunks[:top_k]
        )

    mock_llm = MagicMock(
        return_value={
            "status": "answered",
            "answer": "Employees must change their passwords every 90 days.",
        }
    )

    monkeypatch.setattr(
        rag_service,
        "generate_embedding",
        mock_embedding,
    )

    monkeypatch.setattr(
        rag_service,
        "hybrid_search",
        mock_search,
    )

    monkeypatch.setattr(
        rag_service,
        "generate_answer",
        mock_llm,
    )

    monkeypatch.setattr(rag_service, "get_settings", lambda: mock_settings)
    monkeypatch.setattr(rag_service, "rerank_chunks", mock_reranker)

    return {
        "embedding": mock_embedding,
        "search": mock_search,
        "llm": mock_llm,
        "chunks": mock_chunks,
        "settings": mock_settings,
        "reranker": mock_reranker,
    }


def test_generate_rag_answer_returns_answer_and_sources(
    mock_rag_dependencies,
):
    db = MagicMock()

    result = rag_service.generate_rag_answer(
        db=db,
        question="What is the password policy?",
        top_k=5,
    )

    assert result["status"] == "answered"
    assert result["answer"] == (
        "Employees must change their passwords every 90 days."
    )

    assert len(result["sources"]) == 2

    assert result["sources"][0]["filename"] == "security-policy.pdf"
    assert result["sources"][0]["source_label"] == "Source 1"
    assert result["sources"][0]["chunk_index"] == 2

    assert result["sources"][1]["filename"] == "employee-handbook.pdf"
    assert result["sources"][1]["source_label"] == "Source 2"


def test_generate_rag_answer_calls_services_in_correct_order(
    mock_rag_dependencies,
):
    db = MagicMock()

    rag_service.generate_rag_answer(
        db=db,
        question="What is the password policy?",
        top_k=3,
    )

    mock_rag_dependencies["embedding"].assert_called_once_with(
        "What is the password policy?"
    )

    mock_rag_dependencies["search"].assert_called_once_with(
        db=db,
        query="What is the password policy?",
        query_embedding=[0.1] * 384,
        limit=20,
    )

    mock_rag_dependencies["reranker"].assert_called_once_with(
        question="What is the password policy?",
        chunks=mock_rag_dependencies["chunks"],
        top_k=3,
    )

    mock_rag_dependencies["llm"].assert_called_once()

    llm_context = mock_rag_dependencies["llm"].call_args.kwargs["context"]

    assert "[Source 1]" in llm_context
    assert "security-policy.pdf" in llm_context
    assert "Employees must change passwords every 90 days." in llm_context

    assert "[Source 2]" in llm_context
    assert "employee-handbook.pdf" in llm_context


def test_generate_rag_answer_does_not_call_llm_when_no_chunks_found(
    mock_rag_dependencies,
):
    db = MagicMock()

    mock_rag_dependencies["search"].return_value = []

    result = rag_service.generate_rag_answer(
        db=db,
        question="What is the password policy?",
    )

    assert result["answer"] == rag_service.NO_ANSWER_MESSAGE
    assert result["sources"] == []
    assert result["status"] == "abstained"

    mock_rag_dependencies["llm"].assert_not_called()


@pytest.mark.parametrize(
    "question",
    ["", "   ", None, 123],
)
def test_generate_rag_answer_rejects_invalid_question(question):
    with pytest.raises(ValueError, match="question"):
        rag_service.generate_rag_answer(
            db=MagicMock(),
            question=question,
        )


@pytest.mark.parametrize(
    "top_k",
    [0, -1, 21, True, "5"],
)
def test_generate_rag_answer_rejects_invalid_top_k(top_k):
    with pytest.raises(ValueError, match="top_k"):
        rag_service.generate_rag_answer(
            db=MagicMock(),
            question="What is the password policy?",
            top_k=top_k,
        )


def test_generate_rag_answer_skips_reranking_when_disabled(
    mock_rag_dependencies,
):
    db = MagicMock()

    mock_rag_dependencies["settings"].reranker_enabled = False

    rag_service.generate_rag_answer(
        db=db,
        question="What is the password policy?",
        top_k=3,
    )

    mock_rag_dependencies["search"].assert_called_once_with(
        db=db,
        query="What is the password policy?",
        query_embedding=[0.1] * 384,
        limit=3,
    )

    mock_rag_dependencies["reranker"].assert_not_called()
