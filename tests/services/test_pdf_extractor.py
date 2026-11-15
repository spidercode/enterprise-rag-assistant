import pymupdf
import pytest

from app.services.pdf_extractor import (
    PDFExtractionError,
    extract_text_from_pdf,
)


def create_test_pdf(file_path, text: str = "Enterprise RAG Assistant test"):
    """Create a small PDF for testing."""
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), text)
    document.save(file_path)
    document.close()


def test_extract_text_from_pdf(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    create_test_pdf(pdf_path, "Enterprise RAG Assistant")

    result = extract_text_from_pdf(pdf_path)

    assert "Enterprise RAG Assistant" in result


def test_extract_text_from_multiple_pages(tmp_path):
    pdf_path = tmp_path / "multiple_pages.pdf"

    document = pymupdf.open()

    first_page = document.new_page()
    first_page.insert_text((72, 72), "First page content")

    second_page = document.new_page()
    second_page.insert_text((72, 72), "Second page content")

    document.save(pdf_path)
    document.close()

    result = extract_text_from_pdf(pdf_path)

    assert "First page content" in result
    assert "Second page content" in result


def test_extract_text_from_missing_file():
    with pytest.raises(PDFExtractionError, match="PDF file not found"):
        extract_text_from_pdf("missing.pdf")


def test_extract_text_from_invalid_pdf(tmp_path):
    pdf_path = tmp_path / "invalid.pdf"
    pdf_path.write_text("This is not a PDF", encoding="utf-8")

    with pytest.raises(PDFExtractionError, match="valid, readable PDF"):
        extract_text_from_pdf(pdf_path)


def test_extract_text_from_empty_pdf(tmp_path):
    pdf_path = tmp_path / "empty.pdf"

    document = pymupdf.open()
    document.new_page()
    document.save(pdf_path)
    document.close()

    with pytest.raises(PDFExtractionError, match="No extractable text"):
        extract_text_from_pdf(pdf_path)
