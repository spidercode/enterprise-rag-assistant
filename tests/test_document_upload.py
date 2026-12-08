from concurrent.futures import ThreadPoolExecutor

import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import URL, create_engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings
from app.db.session import get_db
from app.main import app
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.services.pdf_extractor import PDFExtractionError


def create_test_database():
    """Create a session factory connected to the isolated PostgreSQL test DB."""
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

    TestSessionLocal = sessionmaker(
        bind=engine,
        class_=Session,
        autoflush=False,
        expire_on_commit=False,
    )

    return engine, TestSessionLocal


def clear_test_data(session_factory):
    """Remove test records while preserving the database schema."""
    with session_factory() as db:
        db.query(DocumentChunk).delete()
        db.query(Document).delete()
        db.commit()


@pytest.fixture
def client():
    """Provide a PostgreSQL-backed test client."""
    engine, TestSessionLocal = create_test_database()
    clear_test_data(TestSessionLocal)

    def override_get_db():
        with TestSessionLocal() as db:
            yield db

    app.dependency_overrides[get_db] = override_get_db

    try:
        with TestClient(app) as test_client:
            test_client.db_session_factory = TestSessionLocal
            yield test_client
    finally:
        app.dependency_overrides.clear()
        clear_test_data(TestSessionLocal)
        engine.dispose()


@pytest.fixture
def concurrent_client():
    """Provide a PostgreSQL-backed client for concurrency tests."""
    engine, TestSessionLocal = create_test_database()
    clear_test_data(TestSessionLocal)

    def override_get_db():
        with TestSessionLocal() as db:
            yield db

    app.dependency_overrides[get_db] = override_get_db

    try:
        with TestClient(app) as test_client:
            test_client.db_session_factory = TestSessionLocal
            yield test_client
    finally:
        app.dependency_overrides.clear()
        clear_test_data(TestSessionLocal)
        engine.dispose()


@pytest.fixture
def postgres_concurrent_client():
    """Provide an isolated PostgreSQL database for concurrency tests."""

    settings = get_settings()

    database_url = URL.create(
        drivername="postgresql+psycopg",
        username=settings.database_user,
        password=settings.database_password,
        host=settings.database_host,
        port=settings.database_port,
        database="enterprise_rag_test",
    )

    postgres_engine = create_engine(
        database_url,
        pool_pre_ping=True,
    )

    PostgresSessionLocal = sessionmaker(
        bind=postgres_engine,
        class_=Session,
        autoflush=False,
        expire_on_commit=False,
    )

    clear_test_data(PostgresSessionLocal)

    def override_get_db():
        with PostgresSessionLocal() as db:
            yield db

    app.dependency_overrides[get_db] = override_get_db

    try:
        with TestClient(app) as test_client:
            test_client.db_session_factory = PostgresSessionLocal
            yield test_client
    finally:
        app.dependency_overrides.clear()
        postgres_engine.dispose()


def create_test_pdf(text: str = "Enterprise RAG Assistant") -> bytes:
    """Generate a small PDF in memory for testing."""
    document = pymupdf.open()
    page = document.new_page()

    if text:
        page.insert_text((72, 72), text)

    pdf_bytes = document.tobytes()
    document.close()

    return pdf_bytes


def test_upload_valid_pdf_returns_extracted_text_and_saves_metadata(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_bytes = create_test_pdf("Enterprise RAG Assistant")
    generated_texts: list[str] = []

    def fake_generate_embeddings(
        texts: list[str],
    ) -> list[list[float]]:
        generated_texts.extend(texts)

        return [[float(index + 1)] * 384 for index, _ in enumerate(texts)]

    monkeypatch.setattr(
        "app.main.generate_embeddings",
        fake_generate_embeddings,
    )

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "sample.pdf",
                pdf_bytes,
                "application/pdf",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()
    assert data["document_id"] > 0
    assert data["filename"] == "sample.pdf"
    assert data["source_type"] == "pdf"
    assert data["status"] == "processed"
    assert data["size_bytes"] == len(pdf_bytes)
    assert data["character_count"] > 0
    assert data["chunk_count"] >= 1
    assert "Enterprise RAG Assistant" in data["text"]

    with client.db_session_factory() as db:
        saved_document = db.get(Document, data["document_id"])

        assert saved_document is not None
        assert saved_document.filename == "sample.pdf"
        assert saved_document.source_type == "pdf"
        assert saved_document.status == "processed"
        assert saved_document.error_message is None
        saved_chunks = (
            db.query(DocumentChunk)
            .filter(DocumentChunk.document_id == data["document_id"])
            .order_by(DocumentChunk.chunk_index)
            .all()
        )

        assert len(saved_chunks) == data["chunk_count"]
        assert [chunk.chunk_index for chunk in saved_chunks] == list(
            range(data["chunk_count"])
        )
        assert all(chunk.document_id == data["document_id"] for chunk in saved_chunks)
        assert all(chunk.content.strip() for chunk in saved_chunks)

        # Verify that every chunk has its corresponding embedding.
        assert len(generated_texts) == len(saved_chunks)

        for index, saved_chunk in enumerate(saved_chunks):
            assert saved_chunk.content == generated_texts[index]
            assert saved_chunk.embedding is not None
            assert len(saved_chunk.embedding) == 384
            assert saved_chunk.embedding == [float(index + 1)] * 384


def test_upload_rejects_non_pdf_filename(client: TestClient) -> None:
    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "document.txt",
                b"Some text",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 415
    assert "Only PDF files are supported" in response.json()["detail"]


def test_upload_rejects_incorrect_content_type(client: TestClient) -> None:
    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "sample.pdf",
                create_test_pdf(),
                "text/plain",
            )
        },
    )

    assert response.status_code == 415
    assert "Content-Type must be application/pdf" in response.json()["detail"]


def test_upload_rejects_file_larger_than_10_mb(client: TestClient) -> None:
    oversized_pdf = b"%PDF-1.7\n" + (b"x" * (10 * 1024 * 1024))

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "large.pdf",
                oversized_pdf,
                "application/pdf",
            )
        },
    )

    assert response.status_code == 413
    assert "maximum size of 10 MB" in response.json()["detail"]


def test_upload_rejects_invalid_pdf_content(client: TestClient) -> None:
    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "invalid.pdf",
                b"This is not a PDF",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 400
    assert "does not appear to be a valid PDF" in response.json()["detail"]


def test_upload_rejects_pdf_without_extractable_text(
    client: TestClient,
) -> None:
    empty_pdf = create_test_pdf(text="")

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "empty.pdf",
                empty_pdf,
                "application/pdf",
            )
        },
    )

    assert response.status_code == 422
    assert "No extractable text" in response.json()["detail"]


def test_health_endpoint_still_works(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_upload_marks_document_failed_when_extraction_fails(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_extract_text_from_pdf(path):
        raise PDFExtractionError("Simulated extraction failure")

    monkeypatch.setattr(
        "app.main.extract_text_from_pdf",
        fake_extract_text_from_pdf,
    )

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "failed.pdf",
                create_test_pdf(),
                "application/pdf",
            )
        },
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "Simulated extraction failure"

    with client.db_session_factory() as db:
        failed_documents = (
            db.query(Document).filter(Document.filename == "failed.pdf").all()
        )

        assert len(failed_documents) == 1
        assert failed_documents[0].status == "failed"
        assert failed_documents[0].error_message == "PDF extraction failed"


def test_upload_marks_document_failed_when_chunk_persistence_fails(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_generate_embeddings(
        texts: list[str],
    ) -> list[list[float]]:
        return [[0.1] * 384 for _ in texts]

    def fake_save_document_chunks(*args, **kwargs):
        raise SQLAlchemyError("Simulated database failure")

    monkeypatch.setattr(
        "app.main.generate_embeddings",
        fake_generate_embeddings,
    )
    monkeypatch.setattr(
        "app.main.save_document_chunks",
        fake_save_document_chunks,
    )

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "database_failure.pdf",
                create_test_pdf(),
                "application/pdf",
            )
        },
    )

    assert response.status_code == 500
    assert response.json()["detail"] == ("Failed to save the uploaded document.")

    with client.db_session_factory() as db:
        failed_document = (
            db.query(Document).filter(Document.filename == "database_failure.pdf").one()
        )

        assert failed_document.status == "failed"
        assert failed_document.error_message == "Document persistence failed"

        saved_chunks = (
            db.query(DocumentChunk)
            .filter(DocumentChunk.document_id == failed_document.id)
            .all()
        )

        assert saved_chunks == []


def test_concurrent_uploads_are_independent(
    concurrent_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_generate_embedding(texts: list[str]) -> list[list[float]]:
        return [[0.1] * 384 for _ in texts]

    monkeypatch.setattr("app.main.generate_embeddings", fake_generate_embedding)

    upload_data = [
        ("document_a.pdf", "Content for document A"),
        ("document_b.pdf", "Content for document B"),
        ("document_c.pdf", "Content for document C"),
    ]

    def upload_document(item: tuple[str, str]) -> dict:
        filename, text = item

        response = concurrent_client.post(
            "/documents/upload",
            files={"file": (filename, create_test_pdf(text), "application/pdf")},
        )

        assert response.status_code == 200
        return response.json()

    with ThreadPoolExecutor(max_workers=3) as executor:
        responses = list(executor.map(upload_document, upload_data))

    document_ids = [response["document_id"] for response in responses]

    # Every upload should receive a unique document ID.
    assert len(document_ids) == 3
    assert len(set(document_ids)) == 3

    # All uploads should complete successfully.
    assert all(response["status"] == "processed" for response in responses)

    with concurrent_client.db_session_factory() as db:
        for response in responses:
            document = db.get(Document, response["document_id"])

            assert document is not None
            assert document.status == "processed"
            assert document.error_message is None

            chunks = (
                db.query(DocumentChunk)
                .filter(DocumentChunk.document_id == document.id)
                .order_by(DocumentChunk.chunk_index)
                .all()
            )

            assert len(chunks) == response["chunk_count"]
            assert len(chunks) >= 1

            assert all(chunk.document_id == document.id for chunk in chunks)


def test_concurrent_upload_failure_does_not_affect_other_documents(
    concurrent_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services.chunk_persistence import save_document_chunks as original_save

    def fake_generate_embeddings(
        texts: list[str],
    ) -> list[list[float]]:
        return [[0.1] * 384 for _ in texts]

    def controlled_save_document_chunks(
        db: Session,
        document_id: int,
        chunks: list[str],
        embeddings: list[list[float]],
    ) -> int:
        document = db.get(Document, document_id)

        if document is not None and document.filename == "document_b.pdf":
            raise SQLAlchemyError("Simulated persistence failure")

        return original_save(
            db=db,
            document_id=document_id,
            chunks=chunks,
            embeddings=embeddings,
        )

    monkeypatch.setattr(
        "app.main.generate_embeddings",
        fake_generate_embeddings,
    )

    monkeypatch.setattr(
        "app.main.save_document_chunks",
        controlled_save_document_chunks,
    )

    upload_data = [
        ("document_a.pdf", "Content for document A"),
        ("document_b.pdf", "Content for document B"),
        ("document_c.pdf", "Content for document C"),
    ]

    def upload_document(item: tuple[str, str]) -> tuple[str, int]:
        filename, text = item

        response = concurrent_client.post(
            "/documents/upload",
            files={
                "file": (
                    filename,
                    create_test_pdf(text),
                    "application/pdf",
                )
            },
        )

        return filename, response.status_code

    with ThreadPoolExecutor(max_workers=3) as executor:
        responses = list(executor.map(upload_document, upload_data))

    response_by_filename = dict(responses)

    assert response_by_filename["document_a.pdf"] == 200
    assert response_by_filename["document_b.pdf"] == 500
    assert response_by_filename["document_c.pdf"] == 200

    with concurrent_client.db_session_factory() as db:
        for filename in ("document_a.pdf", "document_c.pdf"):
            document = db.query(Document).filter(Document.filename == filename).one()

            assert document.status == "processed"
            assert document.error_message is None

            chunks = (
                db.query(DocumentChunk)
                .filter(DocumentChunk.document_id == document.id)
                .all()
            )

            assert len(chunks) >= 1

        failed_document = (
            db.query(Document).filter(Document.filename == "document_b.pdf").one()
        )

        assert failed_document.status == "failed"
        assert failed_document.error_message == "Document persistence failed"

        failed_chunks = (
            db.query(DocumentChunk)
            .filter(DocumentChunk.document_id == failed_document.id)
            .all()
        )

        assert failed_chunks == []


def test_upload_rejects_duplicate_document(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_bytes = create_test_pdf("Enterprise RAG Assistant")

    def fake_generate_embeddings(
        texts: list[str],
    ) -> list[list[float]]:
        return [[float(index + 1)] * 384 for index, _ in enumerate(texts)]

    monkeypatch.setattr(
        "app.main.generate_embeddings",
        fake_generate_embeddings,
    )

    first_response = client.post(
        "/documents/upload",
        files={
            "file": (
                "first.pdf",
                pdf_bytes,
                "application/pdf",
            )
        },
    )

    assert first_response.status_code == 200

    second_response = client.post(
        "/documents/upload",
        files={
            "file": (
                "second.pdf",
                pdf_bytes,
                "application/pdf",
            )
        },
    )

    assert second_response.status_code == 409
    assert (
        second_response.json()["detail"]["message"]
        == "This document has already been uploaded."
    )
    assert (
        second_response.json()["detail"]["existing_document_id"]
        == first_response.json()["document_id"]
    )


def test_concurrent_duplicate_uploads(
    concurrent_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    pdf_bytes = create_test_pdf("Identical enterprise document")
    barrier = Barrier(2)

    def fake_generate_embeddings(
        texts: list[str],
    ) -> list[list[float]]:
        return [[0.1] * 384 for _ in texts]

    monkeypatch.setattr(
        "app.main.generate_embeddings",
        fake_generate_embeddings,
    )

    def upload_document(filename: str) -> tuple[int, dict]:
        barrier.wait()

        response = concurrent_client.post(
            "/documents/upload",
            files={
                "file": (
                    filename,
                    pdf_bytes,
                    "application/pdf",
                )
            },
        )

        return response.status_code, response.json()

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(
            executor.map(
                upload_document,
                ["document_a.pdf", "document_b.pdf"],
            )
        )

    statuses = sorted(status for status, _ in results)

    assert statuses == [200, 409]

    successful_response = next(body for status, body in results if status == 200)

    conflict_response = next(body for status, body in results if status == 409)

    assert (
        conflict_response["detail"]["existing_document_id"]
        == successful_response["document_id"]
    )

    with concurrent_client.db_session_factory() as db:
        documents = db.query(Document).all()

        assert len(documents) == 1
        assert documents[0].status == "processed"
        assert documents[0].content_hash is not None


def test_postgres_concurrent_duplicate_uploads(
    postgres_concurrent_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    pdf_bytes = create_test_pdf("PostgreSQL concurrent duplicate test")
    barrier = Barrier(2)

    def fake_generate_embeddings(
        texts: list[str],
    ) -> list[list[float]]:
        return [[0.1] * 384 for _ in texts]

    monkeypatch.setattr(
        "app.main.generate_embeddings",
        fake_generate_embeddings,
    )

    def upload_document(filename: str) -> tuple[int, dict]:
        barrier.wait(timeout=10)

        response = postgres_concurrent_client.post(
            "/documents/upload",
            files={
                "file": (
                    filename,
                    pdf_bytes,
                    "application/pdf",
                )
            },
        )

        return response.status_code, response.json()

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(
            executor.map(
                upload_document,
                ["postgres_a.pdf", "postgres_b.pdf"],
            )
        )

    statuses = sorted(status for status, _ in results)

    assert statuses == [200, 409]

    successful_response = next(body for status, body in results if status == 200)

    conflict_response = next(body for status, body in results if status == 409)

    assert (
        conflict_response["detail"]["existing_document_id"]
        == successful_response["document_id"]
    )

    # Verify PostgreSQL contains exactly one document.
    document_id = successful_response["document_id"]

    try:
        with postgres_concurrent_client.db_session_factory() as db:
            documents = db.query(Document).all()

            assert len(documents) == 1

            document = documents[0]

            assert document.id == document_id
            assert document.status == "processed"
            assert document.content_hash is not None

            chunks = (
                db.query(DocumentChunk)
                .filter(DocumentChunk.document_id == document.id)
                .all()
            )

            assert len(chunks) == successful_response["chunk_count"]
            assert len(chunks) >= 1

    finally:
        # Remove only the document created by this test.
        with postgres_concurrent_client.db_session_factory() as db:
            document = db.get(Document, document_id)

            if document is not None:
                db.delete(document)
                db.commit()
