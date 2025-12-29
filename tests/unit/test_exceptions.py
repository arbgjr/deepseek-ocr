"""Unit tests for custom exceptions."""

import pytest

from deepseek_ocr.exceptions import (
    InvalidImageError,
    LowConfidenceError,
    OCRError,
    PDFExtractionError,
)


class TestOCRError:
    """Tests for base OCRError exception."""

    def test_create_with_message(self) -> None:
        """Test creating OCRError with message only."""
        error = OCRError("Test error message")

        assert str(error) == "Test error message"
        assert error.details is None

    def test_create_with_details(self) -> None:
        """Test creating OCRError with details."""
        details = {"key": "value", "count": 42}
        error = OCRError("Test error", details=details)

        assert str(error) == "Test error"
        assert error.details == details
        assert error.details["key"] == "value"

    def test_is_exception(self) -> None:
        """Test that OCRError is an Exception."""
        error = OCRError("Test")
        assert isinstance(error, Exception)


class TestLowConfidenceError:
    """Tests for LowConfidenceError exception."""

    def test_create_with_confidence(self) -> None:
        """Test creating LowConfidenceError with confidence values."""
        error = LowConfidenceError(
            "Low confidence",
            confidence=0.5,
            threshold=0.7,
        )

        assert error.confidence == 0.5
        assert error.threshold == 0.7
        assert "Low confidence" in str(error)

    def test_inherits_from_ocr_error(self) -> None:
        """Test that LowConfidenceError inherits from OCRError."""
        error = LowConfidenceError("Test", confidence=0.5, threshold=0.7)
        assert isinstance(error, OCRError)


class TestInvalidImageError:
    """Tests for InvalidImageError exception."""

    def test_create_with_image_path(self) -> None:
        """Test creating InvalidImageError with image path."""
        error = InvalidImageError(
            "Invalid format",
            image_path="/path/to/image.xyz",
        )

        assert error.image_path == "/path/to/image.xyz"
        assert "Invalid format" in str(error)

    def test_inherits_from_ocr_error(self) -> None:
        """Test that InvalidImageError inherits from OCRError."""
        error = InvalidImageError("Test", image_path="/test.png")
        assert isinstance(error, OCRError)


class TestPDFExtractionError:
    """Tests for PDFExtractionError exception."""

    def test_create_with_pdf_path(self) -> None:
        """Test creating PDFExtractionError with PDF path."""
        error = PDFExtractionError(
            "Extraction failed",
            pdf_path="/path/to/document.pdf",
        )

        assert error.pdf_path == "/path/to/document.pdf"
        assert "Extraction failed" in str(error)

    def test_create_with_details(self) -> None:
        """Test creating PDFExtractionError with details."""
        error = PDFExtractionError(
            "Failed",
            pdf_path="/doc.pdf",
            details={"page": 5, "error": "corrupt"},
        )

        assert error.pdf_path == "/doc.pdf"
        assert error.details["page"] == 5

    def test_inherits_from_ocr_error(self) -> None:
        """Test that PDFExtractionError inherits from OCRError."""
        error = PDFExtractionError("Test", pdf_path="/test.pdf")
        assert isinstance(error, OCRError)


class TestExceptionRaising:
    """Tests for raising and catching exceptions."""

    def test_raise_and_catch_ocr_error(self) -> None:
        """Test raising and catching OCRError."""
        with pytest.raises(OCRError) as exc_info:
            raise OCRError("Test raise")

        assert "Test raise" in str(exc_info.value)

    def test_catch_specific_as_base(self) -> None:
        """Test catching specific exception as base OCRError."""
        with pytest.raises(OCRError):
            raise LowConfidenceError("Test", confidence=0.5, threshold=0.7)

    def test_exception_chaining(self) -> None:
        """Test exception chaining with __cause__."""
        original = ValueError("Original error")
        error = OCRError("Wrapped error")
        error.__cause__ = original

        assert error.__cause__ is original
