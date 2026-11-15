
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.session import Base, get_db
from app.main import app
from app.services.llm_service import LLMServiceError

TEST_DATABASE_URL = "sqlite://"

test_engine = create_engine(
    TEST_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)

TestingSessionLocal = sessionmaker(
    bind=test_engine,
    class_=Session,
    autoflush=False,
    expire_on_commit=False,
)


@pytest.fixture
def client():
    """Provide an isolated in-memory database for each test."""
    Base.metadata.create_all(bind=test_engine)

    def override_get_db():
        with TestingSessionLocal() as db:
            yield db

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=test_engine)


def test_ask_returns_answer_with_sources(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    question = "What is the employee password policy?"

    expected_result = {
        "answer": "Employees must change passwords every 90 days.",
        "sources": [
            {
                "source_label": "Source 1",
                "chunk_id": 1,
                "document_id": 10,
                "chunk_index": 0,
                "filename": "password-policy.pdf",
                "similarity_score": 0.98,
            }
        ],
    }

    def fake_generate_rag_answer(
        db: Session,
        question: str,
        top_k: int,
    ) -> dict:
        assert question == "What is the employee password policy?"
        assert top_k == 5
        return expected_result

    monkeypatch.setattr(
        "app.main.generate_rag_answer",
        fake_generate_rag_answer,
    )

    response = client.post(
        "/ask",
        json={"question": question},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["question"] == question
    assert data["answer"] == expected_result["answer"]
    assert len(data["sources"]) == 1

    source = data["sources"][0]

    assert source["source_label"] == "Source 1"
    assert source["chunk_id"] == 1
    assert source["document_id"] == 10
    assert source["chunk_index"] == 0
    assert source["filename"] == "password-policy.pdf"
    assert source["similarity_score"] == pytest.approx(0.98)


def test_ask_passes_requested_top_k_to_service(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict = {}

    def fake_generate_rag_answer(
        db: Session,
        question: str,
        top_k: int,
    ) -> dict:
        captured["question"] = question
        captured["top_k"] = top_k

        return {
            "answer": "Test answer.",
            "sources": [],
        }

    monkeypatch.setattr(
        "app.main.generate_rag_answer",
        fake_generate_rag_answer,
    )

    response = client.post(
        "/ask",
        json={
            "question": "Password policy",
            "top_k": 3,
        },
    )

    assert response.status_code == 200
    assert captured["question"] == "Password policy"
    assert captured["top_k"] == 3


def test_ask_returns_answer_without_sources(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.main.generate_rag_answer",
        lambda db, question, top_k: {
            "answer": (
                "I couldn't find relevant information "
                "in the provided documents."
            ),
            "sources": [],
        },
    )

    response = client.post(
        "/ask",
        json={"question": "Unknown topic"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["sources"] == []
    assert "couldn't find relevant information" in data["answer"]


@pytest.mark.parametrize(
    "question",
    [
        "",
        "   ",
    ],
)
def test_ask_rejects_empty_question(
    client: TestClient,
    question: str,
) -> None:
    response = client.post(
        "/ask",
        json={"question": question},
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": "Password policy", "top_k": 0},
        {"question": "Password policy", "top_k": 21},
        {"question": "Password policy", "top_k": "invalid"},
        {"question": "Password policy", "top_k": "5"},
    ],
)
def test_ask_rejects_invalid_request(
    client: TestClient,
    payload: dict,
) -> None:
    response = client.post("/ask", json=payload)

    assert response.status_code == 422


def test_ask_handles_database_errors(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_database_error(
        db: Session,
        question: str,
        top_k: int,
    ) -> dict:
        raise SQLAlchemyError("Database connection failed")

    monkeypatch.setattr(
        "app.main.generate_rag_answer",
        raise_database_error,
    )

    response = client.post(
        "/ask",
        json={"question": "Password policy"},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Failed to retrieve document information."
    )


def test_ask_handles_llm_service_errors(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_llm_error(
        db: Session,
        question: str,
        top_k: int,
    ) -> dict:
        raise LLMServiceError("OpenAI request failed.")

    monkeypatch.setattr(
        "app.main.generate_rag_answer",
        raise_llm_error,
    )

    response = client.post(
        "/ask",
        json={"question": "Password policy"},
    )

    assert response.status_code == 502
    assert response.json()["detail"] == (
        "The answer generation service is currently unavailable."
    )
