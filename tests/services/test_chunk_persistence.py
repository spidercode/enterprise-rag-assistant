import pytest
from sqlalchemy import URL, create_engine, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.services.chunk_persistence import save_document_chunks

TEST_EMBEDDINGS = [0.0] * 384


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

    engine = create_engine(database_url, pool_pre_ping=True)

    TestingSessionLocal = sessionmaker(
        bind=engine,
        class_=Session,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )

    with TestingSessionLocal() as session:
        yield session

    engine.dispose()


@pytest.fixture
def document(db_session):
    document = Document(
        filename="test.pdf",
        source_type="pdf",
        source_uri=None,
        status="processed",
        content_hash=("a" * 64),
    )
    db_session.add(document)
    db_session.commit()
    db_session.refresh(document)

    yield document

    db_session.delete(document)
    db_session.commit()


def test_save_document_chunks_persists_chunks(db_session, document):
    chunks = [
        "This is the first chunk.",
        "This is the second chunk.",
        "This is the third chunk.",
    ]

    saved_count = save_document_chunks(
        db_session, document.id, chunks, [TEST_EMBEDDINGS.copy() for _ in chunks]
    )

    saved_chunks = (
        db_session.query(DocumentChunk)
        .filter_by(document_id=document.id)
        .order_by(DocumentChunk.chunk_index)
        .all()
    )

    assert saved_count == 3
    assert len(saved_chunks) == 3

    for saved_chunk in saved_chunks:
        assert saved_chunk.embedding is not None
        assert len(saved_chunk.embedding) == 384


def test_save_document_chunks_returns_zero_for_empty_list(
    db_session,
    document,
):
    saved_count = save_document_chunks(db_session, document.id, [], [])

    assert saved_count == 0
    assert db_session.scalars(select(DocumentChunk)).all() == []


def test_save_document_chunks_rejects_invalid_document_id(db_session):
    with pytest.raises(ValueError, match="document_id"):
        save_document_chunks(db_session, 0, ["A valid chunk"], [])


@pytest.mark.parametrize(
    "chunks",
    [
        "not a list",
        [""],
        ["   "],
        [None],
        ["valid chunk", 123],
    ],
)
def test_save_document_chunks_rejects_invalid_chunks(
    db_session,
    document,
    chunks,
):
    with pytest.raises(ValueError):
        save_document_chunks(db_session, document.id, chunks, [])


def test_save_document_chunks_rolls_back_on_database_error(
    db_session,
    document,
):

    existing_chunk = DocumentChunk(
        document_id=document.id,
        chunk_index=0,
        content="Already stored",
    )
    db_session.add(existing_chunk)
    db_session.commit()

    document_id = document.id

    try:
        with pytest.raises(IntegrityError):
            save_document_chunks(
                db_session,
                document_id,
                ["New chunk zero", "New chunk one"],
                [TEST_EMBEDDINGS.copy(), TEST_EMBEDDINGS.copy()],
            )
    finally:
        # The caller owns the transaction and must roll it back.
        db_session.rollback()

    remaining_chunks = db_session.scalars(
        select(DocumentChunk).where(DocumentChunk.document_id == document_id)
    ).all()

    # The original record remains; neither new record was committed.
    assert len(remaining_chunks) == 1
    assert remaining_chunks[0].content == "Already stored"


def test_save_document_chunks_rejects_mismatched_embeddings(
    db_session,
    document,
):
    chunks = ["First chunk", "Second chunk"]
    embeddings = [TEST_EMBEDDINGS.copy()]

    with pytest.raises(ValueError, match="must match"):
        save_document_chunks(
            db_session,
            document.id,
            chunks,
            embeddings,
        )


def test_save_document_chunks_rejects_invalid_embedding_dimension(
    db_session,
    document,
):
    with pytest.raises(ValueError, match="384 dimensions"):
        save_document_chunks(
            db_session,
            document.id,
            ["A valid chunk"],
            [[0.1, 0.2]],
        )
