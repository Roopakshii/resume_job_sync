"""
utils/pdf_extractor.py
======================
Extracts raw text from an uploaded PDF using pdfplumber.

pdfplumber is preferred over PyPDF2 because it handles:
  - multi-column layouts
  - tables inside PDFs
  - header/footer text
  - varied font encodings

Falls back gracefully if a page yields no text.
"""

from __future__ import annotations

import io
import pdfplumber


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extract all text from a PDF given its raw bytes.

    Parameters
    ----------
    file_bytes : bytes
        Raw bytes of the uploaded PDF file (from st.file_uploader).

    Returns
    -------
    str
        Concatenated text of all pages, separated by newlines.
        Returns an empty string if extraction fails.

    How it works
    ─────────────
    pdfplumber opens the PDF from a BytesIO stream (no temp file needed).
    For each page it calls page.extract_text() which uses pdfminer under
    the hood to parse the PDF content stream and reconstruct character
    positions into readable lines.
    """
    if not file_bytes:
        return ""

    full_text: list[str] = []

    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                try:
                    page_text = page.extract_text()
                    if page_text:
                        full_text.append(page_text)
                except Exception as page_err:
                    # A single bad page shouldn't crash the whole extraction
                    full_text.append(f"[Page {page_num} could not be read: {page_err}]")

    except Exception as e:
        return f"PDF extraction error: {e}"

    return "\n".join(full_text)
