
import pytest
from sqlalchemy import URL, create_engine, delete
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.services.full_text_search import search_full_text

pytestmark = pytest.mark.integration


@pytest.fixture
def db_session():
    settings = get_settings()
    database_url = URL.create(
        drivername="postgresql+psycopg",
        username=settings.database_user,
        password=settings.database_password,
        host=settings.database_host,
        port=settings.database_port,
        database="enterprise_rag_test",
    )

    test_engine = create_engine(
        database_url,
        pool_pre_ping=True,
    )

    TestSessionLocal = sessionmaker(
        bind=test_engine,
        class_=Session,
        autoflush=False,
        expire_on_commit=False,
    )

    try:
        with TestSessionLocal() as db:
            yield db
    finally:
        test_engine.dispose()

@pytest.fixture
def sample_documents(db_session):
    documents = [
        Document(
            filename="password-policy-fts.pdf",
            source_type="pdf",
            status="processed",
            content_hash="c" * 64,
        ),
        Document(
            filename="weather-report-fts.pdf",
            source_type="pdf",
            status="processed",
            content_hash="d" * 64,
        ),
    ]

    db_session.add_all(documents)
    db_session.flush()

    try:
        chunks = [
            DocumentChunk(
                document_id=documents[0].id,
                chunk_index=0,
                content="Employees must change passwords every 90 days.",
            ),
            DocumentChunk(
                document_id=documents[0].id,
                chunk_index=1,
                content="Passwords must contain at least 12 characters.",
            ),
            DocumentChunk(
                document_id=documents[1].id,
                chunk_index=0,
                content="The weather is sunny with clear skies.",
            ),
        ]

        db_session.add_all(chunks)
        db_session.commit()

        yield documents

    finally:
        document_ids = [document.id for document in documents]

        db_session.rollback()

        db_session.execute(
            delete(DocumentChunk).where(
                DocumentChunk.document_id.in_(document_ids)
            )
        )
        db_session.execute(
            delete(Document).where(
                Document.id.in_(document_ids)
            )
        )
        db_session.commit()


def test_search_returns_relevant_chunks(
    db_session,
    sample_documents,
):
    results = search_full_text(
        db=db_session,
        query="password",
        limit=5,
    )

    assert len(results) == 2

    assert all(
        "password" in result["content"].lower()
        for result in results
    )

    assert all("text_score" in result for result in results)


def test_search_respects_result_limit(
    db_session,
    sample_documents,
):
    results = search_full_text(
        db=db_session,
        query="password",
        limit=1,
    )

    assert len(results) == 1


def test_search_returns_empty_list_when_no_match(
    db_session,
    sample_documents,
):
    results = search_full_text(
        db=db_session,
        query="quantum computing",
    )

    assert results == []


@pytest.mark.parametrize(
    "query",
    [
        "",
        "   ",
        None,
        123,
    ],
)
def test_search_rejects_invalid_query(
    db_session,
    query,
):
    with pytest.raises(ValueError):
        search_full_text(
            db=db_session,
            query=query,
        )


@pytest.mark.parametrize(
    "limit",
    [0, -1, 1.5, True],
)
def test_search_rejects_invalid_limit(
    db_session,
    limit,
):
    with pytest.raises(ValueError):
        search_full_text(
            db=db_session,
            query="password",
            limit=limit,
        )
