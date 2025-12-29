"""Unit tests for data models."""

import pytest

from deepseek_ocr.models import OCRConfig, OCRResult, ProcessingStats, TextBlock


class TestOCRConfig:
    """Tests for OCRConfig model."""

    def test_default_values(self) -> None:
        """Test default configuration values."""
        config = OCRConfig()

        assert config.languages == ["pt", "en"]
        assert config.confidence_threshold == 0.7
        assert config.preprocess is True
        assert config.gpu is False

    def test_custom_values(self) -> None:
        """Test custom configuration values."""
        config = OCRConfig(
            languages=["es", "fr"],
            confidence_threshold=0.9,
            preprocess=False,
            gpu=True,
        )

        assert config.languages == ["es", "fr"]
        assert config.confidence_threshold == 0.9
        assert config.preprocess is False
        assert config.gpu is True

    def test_single_language(self) -> None:
        """Test configuration with single language."""
        config = OCRConfig(languages=["en"])

        assert config.languages == ["en"]


class TestTextBlock:
    """Tests for TextBlock model."""

    def test_create_with_bbox(self) -> None:
        """Test creating TextBlock with bounding box."""
        block = TextBlock(
            text="Hello",
            confidence=0.95,
            bbox=[10, 20, 100, 30],
        )

        assert block.text == "Hello"
        assert block.confidence == 0.95
        assert block.bbox == [10, 20, 100, 30]

    def test_create_without_bbox(self) -> None:
        """Test creating TextBlock without bounding box."""
        block = TextBlock(
            text="World",
            confidence=0.85,
        )

        assert block.text == "World"
        assert block.confidence == 0.85
        assert block.bbox is None


class TestOCRResult:
    """Tests for OCRResult model."""

    def test_create_result(self) -> None:
        """Test creating OCRResult."""
        blocks = [
            TextBlock(text="Hello", confidence=0.9),
            TextBlock(text="World", confidence=0.8),
        ]

        result = OCRResult(
            text="Hello World",
            confidence=0.85,
            language_detected="en",
            processing_time_ms=150,
            blocks=blocks,
        )

        assert result.text == "Hello World"
        assert result.confidence == 0.85
        assert result.language_detected == "en"
        assert result.processing_time_ms == 150
        assert len(result.blocks) == 2

    def test_empty_result(self) -> None:
        """Test creating empty OCRResult."""
        result = OCRResult(
            text="",
            confidence=0.0,
            language_detected="unknown",
            processing_time_ms=50,
            blocks=[],
        )

        assert result.text == ""
        assert result.confidence == 0.0
        assert len(result.blocks) == 0


class TestProcessingStats:
    """Tests for ProcessingStats model."""

    def test_create_stats(self) -> None:
        """Test creating ProcessingStats."""
        stats = ProcessingStats(
            pages_processed=10,
            pages_ocr_required=3,
            avg_confidence=0.87,
            total_time_ms=5000,
        )

        assert stats.pages_processed == 10
        assert stats.pages_ocr_required == 3
        assert stats.avg_confidence == 0.87
        assert stats.total_time_ms == 5000

    def test_all_pages_require_ocr(self) -> None:
        """Test stats when all pages require OCR."""
        stats = ProcessingStats(
            pages_processed=5,
            pages_ocr_required=5,
            avg_confidence=0.75,
            total_time_ms=3000,
        )

        assert stats.pages_processed == stats.pages_ocr_required
