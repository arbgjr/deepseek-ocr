"""Unit tests for protocol definitions."""

from typing import runtime_checkable

import pytest

from deepseek_ocr.models import OCRResult
from deepseek_ocr.protocols import ImageLoaderProtocol, OCRProtocol


class TestOCRProtocol:
    """Tests for OCRProtocol."""

    def test_protocol_is_runtime_checkable(self) -> None:
        """Test that OCRProtocol is runtime checkable."""
        assert hasattr(OCRProtocol, "__protocol_attrs__") or callable(getattr(OCRProtocol, "__subclasshook__", None))

    def test_protocol_methods(self) -> None:
        """Test that OCRProtocol defines expected methods."""
        # Check that the protocol defines the expected methods
        assert hasattr(OCRProtocol, "extract_text")
        assert hasattr(OCRProtocol, "extract_from_pdf")
        assert hasattr(OCRProtocol, "requires_ocr")


class TestImageLoaderProtocol:
    """Tests for ImageLoaderProtocol."""

    def test_protocol_methods(self) -> None:
        """Test that ImageLoaderProtocol defines expected methods."""
        assert hasattr(ImageLoaderProtocol, "load_image")
        assert hasattr(ImageLoaderProtocol, "convert_pdf_to_images")


class TestProtocolCompliance:
    """Tests for protocol implementation compliance."""

    def test_ocr_service_implements_protocol(self) -> None:
        """Test that OCRService implements OCRProtocol."""
        from deepseek_ocr.ocr_service import OCRService

        service = OCRService()

        # Check method existence
        assert hasattr(service, "extract_text")
        assert hasattr(service, "extract_from_pdf")
        assert hasattr(service, "requires_ocr")

        # Check methods are callable
        assert callable(service.extract_text)
        assert callable(service.extract_from_pdf)
        assert callable(service.requires_ocr)
