import logging
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, status
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.logging_config import configure_logging
from app.db.health import check_database_connection
from app.db.session import get_db
from app.models.document import Document
from app.schemas.ask import AskRequest, AskResponse
from app.schemas.search import SearchRequest, SearchResponse
from app.services.chunk_persistence import save_document_chunks
from app.services.document_hash import calculate_file_sha256
from app.services.embedding_service import generate_embedding, generate_embeddings
from app.services.llm_service import LLMServiceError
from app.services.pdf_extractor import (
    PDFExtractionError,
    extract_text_from_pdf,
)
from app.services.rag_service import generate_rag_answer
from app.services.semantic_search import search_similar_chunks
from app.services.text_chunker import chunk_text

MAX_PDF_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MB

settings = get_settings()
configure_logging(settings.log_level)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    logger.info(
        "Starting %s in %s environment",
        settings.app_name,
        settings.app_environment,
    )
    yield
    logger.info("Application shutdown complete")


app = FastAPI(
    title="Enterprise RAG Assistant",
    description="An Enterprise Knowledge Assistant powered by RAG.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", tags=["Health"])
def health_check() -> dict[str, str]:
    """Return the application's basic health status."""
    return {"status": "healthy"}


@app.get("/health/db", tags=["Health"])
def database_health_check() -> dict[str, str]:
    """Check database connectivity."""
    if not check_database_connection():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable",
        )

    return {"database": "connected"}


@app.post("/documents/upload", tags=["Documents"])
def upload_pdf(file: UploadFile = File(...), db: Session = Depends(get_db)) -> dict:
    """Validate a PDF, extract its text, and return the extracted content."""

    # Validation 1: Filename should exist and extension should be pdf
    if not file.filename or Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only PDF files are supported.",
        )

    # Validation 2: Content type should be application/pdf
    if file.content_type != "application/pdf":
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Content-Type must be application/pdf.",
        )

    temporary_path: Path | None = None
    document_id: int | None = None

    def mark_document_failed(error_msg: str) -> None:
        if document_id is None:
            return

        try:
            db.rollback()

            document_record = db.get(Document, document_id)

            if document_record is None:
                return

            document_record.status = "failed"
            document_record.error_message = error_msg
            db.commit()

            logger.warning(
                "Document ingestion failed: document_id=%s, reason=%s",
                document_id,
                error_msg,
            )
        except SQLAlchemyError:
            db.rollback()
            logger.exception(
                "Could not persist failed status: document_id=%s", document_id
            )

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            suffix=".pdf",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            total_size = 0
            pdf_header = bytearray()

            while True:
                chunk = file.file.read(UPLOAD_CHUNK_SIZE)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_PDF_SIZE_BYTES:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail="PDF exceeds the maximum size of 10 MB.",
                    )

                if len(pdf_header) < 1024:
                    remaining = 1024 - len(pdf_header)
                    pdf_header.extend(chunk[:remaining])

                temporary_file.write(chunk)

        if b"%PDF-" not in pdf_header:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="The uploaded file does not appear to be a valid PDF.",
            )

        content_hash = calculate_file_sha256(temporary_path)

        existing_document = (
            db.query(Document).filter(Document.content_hash == content_hash)
        ).first()

        if existing_document is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "message": "This document has already been uploaded.",
                    "existing_document_id": existing_document.id,
                    "filename": existing_document.filename,
                    "status": existing_document.status,
                },
            )

        # Transaction 1: Register the document permanently.
        document = Document(
            filename=Path(file.filename.replace("\\", "/")).name,
            source_type="pdf",
            source_uri=None,
            status="pending",
            content_hash=content_hash,
        )

        db.add(document)
        db.commit()
        db.refresh(document)

        document_id = document.id

        # Persist processing status before starting ingestion.
        document.status = "processing"
        db.commit()

        # Extract text and generate embeddings.
        extracted_text = extract_text_from_pdf(temporary_path)
        chunks = chunk_text(extracted_text)
        embeddings = generate_embeddings(chunks)

        # Transaction 2: Save chunks and mark document processed.
        document = db.get(Document, document_id)

        if document is None:
            raise RuntimeError("Document record disappeared during ingestion.")

        chunk_count = save_document_chunks(
            db=db, document_id=document.id, chunks=chunks, embeddings=embeddings
        )

        document.status = "processed"
        document.error_message = None
        db.commit()
        db.refresh(document)

        logger.info(
            "PDF ingested successfully: document_id=%s, filename=%s, "
            "size_bytes=%d, characters=%d, chunks=%d",
            document.id,
            document.filename,
            total_size,
            len(extracted_text),
            chunk_count,
        )

        return {
            "document_id": document.id,
            "filename": document.filename,
            "source_type": document.source_type,
            "status": document.status,
            "size_bytes": total_size,
            "character_count": len(extracted_text),
            "chunk_count": chunk_count,
            "text": extracted_text,
        }
    except HTTPException:
        raise
    except IntegrityError as exc:
        db.rollback()

        if document_id is None:
            existing_document = (
                db.query(Document).filter(Document.content_hash == content_hash).first()
            )

            if existing_document is not None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail={
                        "message": "This document has already been uploaded.",
                        "existing_document_id": existing_document.id,
                        "filename": existing_document.filename,
                        "status": existing_document.status,
                    },
                ) from exc

        mark_document_failed("Document persistence failed")

        logger.exception("Database integrity error while ingesting PDF")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save the uploaded document.",
        ) from exc
    except PDFExtractionError as exc:
        mark_document_failed("PDF extraction failed")

        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        mark_document_failed("Document persistence failed")

        logger.exception("Database error while ingesting PDF")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save the uploaded document.",
        ) from exc
    except Exception as exc:
        db.rollback()
        mark_document_failed("Unexpected ingestion failure")
        logger.exception("Unexpected error while ingesting PDF.")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred during document ingestion.",
        ) from exc
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

        file.file.close()


@app.post("/search", response_model=SearchResponse, tags=["Search"])
def search_documents(
    request: SearchRequest, db: Session = Depends(get_db)
) -> SearchResponse:
    query = request.query.strip()

    if not query:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT)

    try:
        query_embedding = generate_embedding(query)

        results = search_similar_chunks(
            db=db, query_embedding=query_embedding, limit=request.top_k
        )

        return SearchResponse(query=query, results=results)

    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to search documents.",
        ) from exc


@app.post("/ask", response_model=AskResponse, tags=["RAG"])
def ask_documents(request: AskRequest, db: Session = Depends(get_db)) -> AskResponse:
    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Question cannot be empty",
        )

    try:
        result = generate_rag_answer(db, question=question, top_k=request.top_k)

        return AskResponse(
            question=question, answer=result["answer"], sources=result["sources"]
        )

    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve document information.",
        ) from exc

    except LLMServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The answer generation service is currently unavailable.",
        ) from exc
