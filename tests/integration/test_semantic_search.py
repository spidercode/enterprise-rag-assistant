import pytest
from sqlalchemy import delete

from app.db.session import SessionLocal
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.services.semantic_search import search_similar_chunks

pytestmark = pytest.mark.integration


@pytest.fixture
def db_session():
    with SessionLocal() as db:
        yield db


@pytest.fixture
def sample_documents(db_session):
    documents = [
        Document(
            filename="password-policy.pdf",
            source_type="pdf",
            status="processed",
        ),
        Document(
            filename="weather-report.pdf",
            source_type="pdf",
            status="processed",
        ),
    ]

    db_session.add_all(documents)
    db_session.flush()

    chunks = [
        DocumentChunk(
            document_id=documents[0].id,
            chunk_index=0,
            content="Employees must change passwords every 90 days.",
            embedding=[1.0] + [0.0] * 383,
        ),
        DocumentChunk(
            document_id=documents[0].id,
            chunk_index=1,
            content="Passwords must contain at least 12 characters.",
            embedding=[0.9, 0.1] + [0.0] * 382,
        ),
        DocumentChunk(
            document_id=documents[1].id,
            chunk_index=0,
            content="The weather is sunny with clear skies.",
            embedding=[0.0, 1.0] + [0.0] * 382,
        ),
    ]

    db_session.add_all(chunks)
    db_session.commit()

    yield documents

    db_session.execute(
        delete(DocumentChunk).where(
            DocumentChunk.document_id.in_(
                [document.id for document in documents]
            )
        )
    )
    db_session.execute(
        delete(Document).where(
            Document.id.in_([document.id for document in documents])
        )
    )
    db_session.commit()


def test_search_returns_most_similar_chunks_first(
    db_session,
    sample_documents,
):
    query_embedding = [1.0] + [0.0] * 383

    results = search_similar_chunks(
        db=db_session,
        query_embedding=query_embedding,
        limit=3,
    )

    assert len(results) == 3

    assert results[0]["content"] == (
        "Employees must change passwords every 90 days."
    )
    assert results[0]["filename"] == "password-policy.pdf"
    assert results[0]["similarity_score"] == pytest.approx(1.0)

    assert results[1]["content"] == (
        "Passwords must contain at least 12 characters."
    )

    assert results[0]["similarity_score"] > results[1]["similarity_score"]
    assert results[1]["similarity_score"] > results[2]["similarity_score"]


def test_search_respects_result_limit(
    db_session,
    sample_documents,
):
    query_embedding = [1.0] + [0.0] * 383

    results = search_similar_chunks(
        db=db_session,
        query_embedding=query_embedding,
        limit=2,
    )

    assert len(results) == 2


@pytest.mark.parametrize(
    "query_embedding",
    [
        None,
        "invalid",
        [0.1, 0.2],
    ],
)
def test_search_rejects_invalid_embedding(
    db_session,
    query_embedding,
):
    with pytest.raises(ValueError):
        search_similar_chunks(
            db=db_session,
            query_embedding=query_embedding,
        )


@pytest.mark.parametrize("limit", [0, -1, 1.5, True])
def test_search_rejects_invalid_limit(
    db_session,
    limit,
):
    with pytest.raises(ValueError):
        search_similar_chunks(
            db=db_session,
            query_embedding=[1.0] + [0.0] * 383,
            limit=limit,
        )
