import numpy as np
import pytest

from app.services.embedding_service import (
    EMBEDDING_DIMENSION,
    generate_embedding,
    generate_embeddings,
    get_embedding_model,
)


@pytest.fixture(scope="module")
def embedding_model():
    """Load the model once for this test module."""
    return get_embedding_model()


def test_generate_embedding_returns_384_floats(embedding_model):
    embedding = generate_embedding(
        "Employees must change their passwords every 90 days."
    )

    assert isinstance(embedding, list)
    assert len(embedding) == EMBEDDING_DIMENSION
    assert all(isinstance(value, float) for value in embedding)


def test_generate_embedding_returns_normalized_vector(embedding_model):
    embedding = generate_embedding("Employees must change their passwords.")

    assert np.linalg.norm(embedding) == pytest.approx(1.0, abs=1e-5)


def test_generate_embedding_rejects_empty_text():
    with pytest.raises(ValueError, match="text cannot be empty"):
        generate_embedding("   ")


def test_generate_embedding_rejects_non_string_input():
    with pytest.raises(TypeError, match="text must be a string"):
        generate_embedding(123)


def test_get_embedding_model_reuses_cached_instance():
    first_model = get_embedding_model()
    second_model = get_embedding_model()

    assert first_model is second_model

def test_generate_embeddings_returns_one_vector_per_text(embedding_model):
    texts = [
        "Employees must change their passwords every 90 days.",
        "Staff must update their passwords every three months.",
        "The weather is sunny today."
    ]

    embeddings = generate_embeddings(texts)

    assert len(embeddings) == len(texts)
    assert all(len(embedding) == EMBEDDING_DIMENSION for embedding in embeddings)
    assert all(
        isinstance(value, float)
        for embedding in embeddings
        for value in embedding
    )


def test_generate_embeddings_returns_empty_list_for_empty_input():
    assert generate_embeddings([]) == []


def test_generate_embeddings_rejects_non_list_input():
    with pytest.raises(TypeError, match="texts must be a list of strings"):
        generate_embeddings("This is not a list")


def test_generate_embeddings_rejects_non_string_items():
    with pytest.raises(ValueError, match="every item in texts must be a string"):
        generate_embeddings(["Valid text", 123])


def test_generate_embeddings_rejects_empty_strings():
    with pytest.raises(ValueError, match="texts cannot contain empty strings"):
        generate_embeddings(["Valid text", "   "])


def test_generate_embeddings_returns_normalized_vectors(embedding_model):
    embeddings = generate_embeddings(
        [
            "Employees must change their passwords.",
            "The weather is sunny today."
        ]
    )

    for embedding in embeddings:
        assert np.linalg.norm(embedding) == pytest.approx(1.0, abs=1e-5)
