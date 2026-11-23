import hashlib

from app.services.document_hash import calculate_file_sha256


def test_calculate_file_sha256_returns_expected_hash(tmp_path):
    content = b"Enterprise RAG Assistant"

    file_path = tmp_path / "document.pdf"
    file_path.write_bytes(content)

    expected_hash = hashlib.sha256(content).hexdigest()

    actual_hash = calculate_file_sha256(file_path)

    assert actual_hash == expected_hash


def test_identical_files_have_same_hash(tmp_path):
    content = b"Same PDF content"

    first_file = tmp_path / "first.pdf"
    second_file = tmp_path / "second.pdf"

    first_file.write_bytes(content)
    second_file.write_bytes(content)

    assert calculate_file_sha256(first_file) == (calculate_file_sha256(second_file))


def test_different_files_have_different_hashes(tmp_path):
    first_file = tmp_path / "first.pdf"
    second_file = tmp_path / "second.pdf"

    first_file.write_bytes(b"Document A")
    second_file.write_bytes(b"Document B")

    assert calculate_file_sha256(first_file) != (calculate_file_sha256(second_file))
