
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.session import Base, get_db
from app.main import app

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


def test_search_returns_relevant_chunks(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    query = "What is the employee password policy?"

    expected_embedding = [0.1] * 384
    expected_results = [
        {
            "chunk_id": 1,
            "document_id": 10,
            "chunk_index": 0,
            "content": "Employees must change passwords every 90 days.",
            "filename": "password-policy.pdf",
            "similarity_score": 0.98,
        }
    ]

    def fake_generate_embedding(text: str) -> list[float]:
        assert text == query
        return expected_embedding

    def fake_search_similar_chunks(
        db: Session,
        query_embedding: list[float],
        limit: int,
    ) -> list[dict]:
        assert query_embedding == expected_embedding
        assert limit == 5
        return expected_results

    monkeypatch.setattr(
        "app.main.generate_embedding",
        fake_generate_embedding,
    )
    monkeypatch.setattr(
        "app.main.search_similar_chunks",
        fake_search_similar_chunks,
    )

    response = client.post(
        "/search",
        json={"query": query},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["query"] == query
    assert len(data["results"]) == 1

    result = data["results"][0]

    assert result["chunk_id"] == 1
    assert result["document_id"] == 10
    assert result["chunk_index"] == 0
    assert result["content"] == expected_results[0]["content"]
    assert result["filename"] == "password-policy.pdf"
    assert result["similarity_score"] == pytest.approx(0.98)


def test_search_passes_requested_top_k_to_service(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict = {}

    monkeypatch.setattr(
        "app.main.generate_embedding",
        lambda text: [0.1] * 384,
    )

    def fake_search_similar_chunks(
        db: Session,
        query_embedding: list[float],
        limit: int,
    ) -> list[dict]:
        captured["limit"] = limit
        return []

    monkeypatch.setattr(
        "app.main.search_similar_chunks",
        fake_search_similar_chunks,
    )

    response = client.post(
        "/search",
        json={
            "query": "Password policy",
            "top_k": 3,
        },
    )

    assert response.status_code == 200
    assert captured["limit"] == 3
    assert response.json()["results"] == []


@pytest.mark.parametrize(
    "query",
    [
        "",
        "   ",
    ],
)
def test_search_rejects_empty_query(
    client: TestClient,
    query: str,
) -> None:
    response = client.post(
        "/search",
        json={"query": query},
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"query": "Password policy", "top_k": 0},
        {"query": "Password policy", "top_k": 21},
        {"query": "Password policy", "top_k": "invalid"},
    ],
)
def test_search_rejects_invalid_request(
    client: TestClient,
    payload: dict,
) -> None:
    response = client.post("/search", json=payload)

    assert response.status_code == 422


def test_search_returns_empty_results_when_no_chunks_match(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.main.generate_embedding",
        lambda text: [0.1] * 384,
    )
    monkeypatch.setattr(
        "app.main.search_similar_chunks",
        lambda db, query_embedding, limit: [],
    )

    response = client.post(
        "/search",
        json={"query": "Unknown topic"},
    )

    assert response.status_code == 200
    assert response.json()["results"] == []


def test_search_handles_database_errors(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sqlalchemy.exc import SQLAlchemyError

    monkeypatch.setattr(
        "app.main.generate_embedding",
        lambda text: [0.1] * 384,
    )

    def raise_database_error(
        db: Session,
        query_embedding: list[float],
        limit: int,
    ) -> list[dict]:
        raise SQLAlchemyError("Database connection failed")

    monkeypatch.setattr(
        "app.main.search_similar_chunks",
        raise_database_error,
    )

    response = client.post(
        "/search",
        json={"query": "Password policy"},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to search documents."
