from app.services.text_chunker import chunk_text


def test_short_test_returns_single_chunk():
    short_text = "Enterprise rag assistant"
    chunks = chunk_text(short_text)

    assert len(chunks) == 1


def test_long_text_returns_multiple_chunks():
    long_text = "A" * 2500
    chunks = chunk_text(long_text)

    assert len(chunks) == 3
