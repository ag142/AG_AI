# ============================================================
# tools/pdf_parser.py — PDF text extraction with OCR fallback
#
# Strategy:
#  1. Try pdfplumber (fast, accurate for digital PDFs)
#  2. If text is too short (<100 chars), fall back to PyMuPDF
#  3. If still short (scanned PDF), fall back to pytesseract OCR
# ============================================================

import io
import logging
import os
from pathlib import Path
from typing import Union

logger = logging.getLogger(__name__)


def extract_text_from_pdf(source: Union[str, bytes, Path]) -> str:
    """
    Extract text from a PDF file.

    Args:
        source: File path (str/Path) OR raw bytes from an upload.

    Returns:
        Extracted text string. Empty string on failure.
    """
    raw_bytes = _get_bytes(source)
    if not raw_bytes:
        return ""

    # ── Attempt 1: pdfplumber ────────────────────────────────
    try:
        text = _extract_pdfplumber(raw_bytes)
        if len(text.strip()) >= 100:
            logger.debug("pdfplumber extraction successful.")
            return text
        logger.debug("pdfplumber returned short text; trying PyMuPDF.")
    except Exception as e:
        logger.warning(f"pdfplumber failed: {e}")

    # ── Attempt 2: PyMuPDF (fitz) ────────────────────────────
    try:
        text = _extract_pymupdf(raw_bytes)
        if len(text.strip()) >= 100:
            logger.debug("PyMuPDF extraction successful.")
            return text
        logger.debug("PyMuPDF returned short text; trying OCR.")
    except Exception as e:
        logger.warning(f"PyMuPDF failed: {e}")

    # ── Attempt 3: OCR via pytesseract ───────────────────────
    try:
        text = _extract_ocr(raw_bytes)
        logger.info("OCR extraction used (scanned PDF detected).")
        return text
    except Exception as e:
        logger.error(f"OCR extraction failed: {e}")
        return ""


# ── Private helpers ──────────────────────────────────────────

def _get_bytes(source: Union[str, bytes, Path]) -> bytes:
    if isinstance(source, bytes):
        return source
    path = Path(source)
    if path.exists():
        return path.read_bytes()
    logger.error(f"PDF source not found: {source}")
    return b""


def _extract_pdfplumber(data: bytes) -> str:
    import pdfplumber
    text_parts = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            text_parts.append(page_text)
    return "\n".join(text_parts)


def _extract_pymupdf(data: bytes) -> str:
    import fitz  # PyMuPDF
    text_parts = []
    doc = fitz.open(stream=data, filetype="pdf")
    for page in doc:
        text_parts.append(page.get_text())
    doc.close()
    return "\n".join(text_parts)


def _extract_ocr(data: bytes) -> str:
    """
    Rasterise PDF pages and run Tesseract OCR.
    Requires: tesseract-ocr system package + pytesseract + Pillow + PyMuPDF.
    """
    import fitz
    from PIL import Image
    import pytesseract

    text_parts = []
    doc = fitz.open(stream=data, filetype="pdf")
    for page in doc:
        # Render at 300 DPI for good OCR quality
        mat = fitz.Matrix(300 / 72, 300 / 72)
        pix = page.get_pixmap(matrix=mat)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        page_text = pytesseract.image_to_string(img)
        text_parts.append(page_text)
    doc.close()
    return "\n".join(text_parts)