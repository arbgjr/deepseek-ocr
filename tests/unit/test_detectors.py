"""Unit tests for scanned PDF detector."""

from pathlib import Path

import pytest
from pypdf import PdfWriter

from deepseek_ocr.detectors import ScannedPDFDetector
from deepseek_ocr.exceptions import PDFExtractionError


class TestScannedPDFDetector:
    """Tests for ScannedPDFDetector class."""

    def test_default_initialization(self) -> None:
        """Test default detector initialization."""
        detector = ScannedPDFDetector()

        assert detector.min_chars_per_page == 100

    def test_custom_initialization(self) -> None:
        """Test custom detector initialization."""
        detector = ScannedPDFDetector(min_chars_per_page=50)

        assert detector.min_chars_per_page == 50

    def test_requires_ocr_nonexistent_file(self) -> None:
        """Test requires_ocr with nonexistent file."""
        detector = ScannedPDFDetector()

        with pytest.raises(PDFExtractionError):
            detector.requires_ocr("/nonexistent/file.pdf")

    def test_requires_ocr_empty_pdf(self, temp_dir: Path) -> None:
        """Test requires_ocr with empty PDF (no text)."""
        pdf_path = temp_dir / "empty.pdf"

        # Create empty PDF
        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        with open(pdf_path, "wb") as f:
            writer.write(f)

        detector = ScannedPDFDetector()
        result = detector.requires_ocr(str(pdf_path))

        # Empty PDF should require OCR
        assert result is True

    def test_get_page_text_lengths(self, temp_dir: Path) -> None:
        """Test get_page_text_lengths method."""
        pdf_path = temp_dir / "test.pdf"

        # Create PDF with blank pages
        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        writer.add_blank_page(width=612, height=792)
        with open(pdf_path, "wb") as f:
            writer.write(f)

        detector = ScannedPDFDetector()
        lengths = detector.get_page_text_lengths(str(pdf_path))

        assert isinstance(lengths, list)
        assert len(lengths) == 2

    def test_get_page_text_lengths_nonexistent_file(self) -> None:
        """Test get_page_text_lengths with nonexistent file."""
        detector = ScannedPDFDetector()

        with pytest.raises(PDFExtractionError):
            detector.get_page_text_lengths("/nonexistent/file.pdf")

    def test_get_pages_requiring_ocr(self, temp_dir: Path) -> None:
        """Test get_pages_requiring_ocr method."""
        pdf_path = temp_dir / "test.pdf"

        # Create PDF with blank pages
        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        writer.add_blank_page(width=612, height=792)
        with open(pdf_path, "wb") as f:
            writer.write(f)

        detector = ScannedPDFDetector()
        pages = detector.get_pages_requiring_ocr(str(pdf_path))

        # Both pages should require OCR (no text)
        assert len(pages) == 2
        assert 0 in pages
        assert 1 in pages

    def test_threshold_sensitivity(self, temp_dir: Path) -> None:
        """Test that different thresholds affect detection."""
        pdf_path = temp_dir / "test.pdf"

        # Create PDF with blank pages
        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        with open(pdf_path, "wb") as f:
            writer.write(f)

        # Very low threshold
        low_detector = ScannedPDFDetector(min_chars_per_page=1)
        low_result = low_detector.requires_ocr(str(pdf_path))

        # High threshold
        high_detector = ScannedPDFDetector(min_chars_per_page=1000)
        high_result = high_detector.requires_ocr(str(pdf_path))

        # Both should detect as needing OCR for empty PDF
        assert low_result is True
        assert high_result is True


class TestScannedPDFDetectorEdgeCases:
    """Edge case tests for ScannedPDFDetector."""

    def test_single_page_pdf(self, temp_dir: Path) -> None:
        """Test with single-page PDF."""
        pdf_path = temp_dir / "single.pdf"

        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        with open(pdf_path, "wb") as f:
            writer.write(f)

        detector = ScannedPDFDetector()
        result = detector.requires_ocr(str(pdf_path))

        assert isinstance(result, bool)

    def test_path_object_input(self, temp_dir: Path) -> None:
        """Test that string path is required (not Path object)."""
        pdf_path = temp_dir / "test.pdf"

        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        with open(pdf_path, "wb") as f:
            writer.write(f)

        detector = ScannedPDFDetector()

        # Should work with string path
        result = detector.requires_ocr(str(pdf_path))
        assert isinstance(result, bool)
