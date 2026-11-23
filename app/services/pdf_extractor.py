from pathlib import Path

import pymupdf


class PDFExtractionError(Exception):
    """Raised when text cannot be extracted from a PDF."""


def extract_text_from_pdf(file_path: str | Path):

    if not file_path:
        raise PDFExtractionError("File Path cannot be empty.")

    path = Path(file_path)

    if not path.is_file():
        raise PDFExtractionError(f"PDF file not found: {path.name}")

    try:
        with pymupdf.open(path) as document:
            if document.is_encrypted:
                raise PDFExtractionError("Encrypted PDFs are not supported")

            if document.page_count == 0:
                raise PDFExtractionError("The PDF contains no pages.")

            pages = [page.get_text("text") for page in document]
    except PDFExtractionError:
        raise
    except (pymupdf.FileDataError, pymupdf.EmptyFileError) as exc:
        raise PDFExtractionError("The file is not a valid, readable PDF.") from exc
    except Exception as exc:
        raise PDFExtractionError("Failed to extract text from the PDF.") from exc

    extracted_text = "\n\n".join(pages).strip()
    if not extracted_text:
        raise PDFExtractionError(
            "No extractable text was found. The PDF may contain scanned images."
        )

    return extracted_text
