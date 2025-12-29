"""Scanned PDF detection utilities."""

import logging
from pathlib import Path

from pypdf import PdfReader

from deepseek_ocr.exceptions import PDFExtractionError

logger = logging.getLogger(__name__)


class ScannedPDFDetector:
    """Detects whether a PDF is scanned (image-based) or has native text."""

    def __init__(self, min_chars_per_page: int = 100) -> None:
        """Initialize the detector.

        Args:
            min_chars_per_page: Minimum characters per page to consider as native text.
        """
        self.min_chars_per_page = min_chars_per_page

    def requires_ocr(self, pdf_path: str) -> bool:
        """Check if a PDF requires OCR (is scanned).

        A PDF is considered scanned if most pages have less than
        min_chars_per_page characters of extractable text.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            True if the PDF is scanned and requires OCR.
        """
        path = Path(pdf_path)
        if not path.exists():
            raise PDFExtractionError(
                f"PDF file not found: {pdf_path}",
                pdf_path=pdf_path,
            )

        try:
            reader = PdfReader(pdf_path)
            total_pages = len(reader.pages)

            if total_pages == 0:
                logger.warning(f"PDF has no pages: {pdf_path}")
                return False

            scanned_pages = 0
            for page_num, page in enumerate(reader.pages):
                try:
                    text = page.extract_text() or ""
                    if len(text.strip()) < self.min_chars_per_page:
                        scanned_pages += 1
                except Exception as e:
                    logger.warning(f"Failed to extract text from page {page_num}: {e}")
                    scanned_pages += 1

            # Consider PDF scanned if more than 50% of pages lack text
            scanned_ratio = scanned_pages / total_pages
            is_scanned = scanned_ratio > 0.5

            logger.info(
                f"PDF analysis: {pdf_path} - {scanned_pages}/{total_pages} pages scanned "
                f"({scanned_ratio:.1%}), requires_ocr={is_scanned}"
            )

            return is_scanned

        except Exception as e:
            raise PDFExtractionError(
                f"Failed to analyze PDF: {e}",
                pdf_path=pdf_path,
                details={"error": str(e)},
            ) from e

    def get_page_text_lengths(self, pdf_path: str) -> list[int]:
        """Get the text length of each page in the PDF.

        Useful for identifying which specific pages need OCR.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            List of text lengths per page.
        """
        try:
            reader = PdfReader(pdf_path)
            lengths = []

            for page in reader.pages:
                try:
                    text = page.extract_text() or ""
                    lengths.append(len(text.strip()))
                except Exception:
                    lengths.append(0)

            return lengths

        except Exception as e:
            raise PDFExtractionError(
                f"Failed to get page text lengths: {e}",
                pdf_path=pdf_path,
            ) from e

    def get_pages_requiring_ocr(self, pdf_path: str) -> list[int]:
        """Get list of page numbers that require OCR.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            List of 0-indexed page numbers that need OCR.
        """
        lengths = self.get_page_text_lengths(pdf_path)
        return [
            i for i, length in enumerate(lengths)
            if length < self.min_chars_per_page
        ]
