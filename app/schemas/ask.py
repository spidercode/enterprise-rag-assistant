
from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=2000,
        description="Natural language question about uploaded documents",
    )

    top_k: int = Field(
        default=5,
        strict=True,
        ge=1,
        le=20,
        description="Maximum number of relevant chunks to retrieve",
    )


class AskSource(BaseModel):
    source_label: str
    chunk_id: int
    document_id: int
    chunk_index: int
    filename: str
    similarity_score: float


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[AskSource]
