from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Load the embedding model once and reuse it"""
    return SentenceTransformer(MODEL_NAME, device="cpu")

def generate_embedding(text: str) -> list[float]:
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    if not text.strip():
        raise ValueError("text cannot be empty")

    model = get_embedding_model()

    embedding = model.encode(text, convert_to_numpy=True, normalize_embeddings=True)


    if embedding.shape != (EMBEDDING_DIMENSION, ):
        raise ValueError(
            f"Expected {EMBEDDING_DIMENSION} embedding dimensions, "
            f"received {embedding.shape}"
        )

    if not np.isfinite(embedding).all():
        raise ValueError("Embedding contains non-finite values")

    return embedding.tolist()


def generate_embeddings(texts: list[str]) -> list[list[float]]:
    if not isinstance(texts, list):
        raise TypeError("texts must be a list of strings")

    if not  all(isinstance(text, str) for text in texts):
        raise ValueError("every item in texts must be a string")

    if any(not text.strip() for text in texts):
        raise ValueError("texts cannot contain empty strings")

    if not texts:
        return []

    model = get_embedding_model()

    embeddings = model.encode(texts, batch_size=32,
                              convert_to_numpy=True,
                              normalize_embeddings=True,
                              show_progress_bar=False)


    if embeddings.shape != (len(texts), EMBEDDING_DIMENSION):
        raise ValueError(
            f"Expected embedding shape "
            f"({len(texts)}, {EMBEDDING_DIMENSION}), "
            f"received {embeddings.shape}"
        )

    if not np.isfinite(embeddings).all():
        raise ValueError("Embedding contains non-finite values")

    return embeddings.tolist()
