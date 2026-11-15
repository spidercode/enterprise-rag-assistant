from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, ForeignKey, Integer, Text, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.session import Base


class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "chunk_index",
            name="uq_document_chunks_document_id_chunk_index",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True, index=True, nullable=False)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("documents.id",  ondelete="CASCADE"),
        nullable=False,
        index=True)

    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)

    content: Mapped[str] = mapped_column(Text, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now())

    document: Mapped["Document"] = relationship(back_populates="chunks") # noqa: F821

    embedding: Mapped[list[float] | None] = mapped_column(Vector(384), nullable=True)
