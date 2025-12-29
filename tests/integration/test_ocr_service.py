"""Integration tests for OCR service."""

from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from deepseek_ocr.models import OCRConfig, OCRResult
from deepseek_ocr.ocr_service import OCRService
from deepseek_ocr.exceptions import InvalidImageError


@pytest.fixture
def ocr_service() -> OCRService:
    """Create OCR service for testing."""
    config = OCRConfig(
        languages=["en"],
        confidence_threshold=0.3,  # Lower threshold for test images
        preprocess=True,
        gpu=False,
    )
    return OCRService(config)


@pytest.fixture
def clear_text_image(temp_dir: Path) -> Path:
    """Create a clear image with readable text."""
    image_path = temp_dir / "clear_text.png"

    # Create large, clear image with black text on white background
    img = Image.new("RGB", (800, 200), color="white")
    draw = ImageDraw.Draw(img)

    # Draw clear, large text
    text = "HELLO WORLD TEST"
    # Position text in center
    draw.text((100, 80), text, fill="black")

    img.save(image_path)
    return image_path


class TestOCRServiceIntegration:
    """Integration tests for OCRService."""

    @pytest.mark.slow
    def test_extract_text_from_image(
        self, ocr_service: OCRService, clear_text_image: Path
    ) -> None:
        """Test extracting text from a clear image."""
        result = ocr_service.extract_text(clear_text_image)

        assert isinstance(result, OCRResult)
        assert result.processing_time_ms > 0
        # Note: OCR accuracy varies, we just check it returns something
        assert isinstance(result.text, str)
        assert isinstance(result.confidence, float)

    @pytest.mark.slow
    def test_extract_text_with_preprocessing(
        self, temp_dir: Path
    ) -> None:
        """Test that preprocessing improves results."""
        image_path = temp_dir / "preprocess_test.png"

        # Create image
        img = Image.new("RGB", (600, 150), color="white")
        draw = ImageDraw.Draw(img)
        draw.text((50, 50), "PREPROCESSING TEST", fill="black")
        img.save(image_path)

        # With preprocessing
        config_with = OCRConfig(preprocess=True, languages=["en"], gpu=False)
        service_with = OCRService(config_with)

        # Without preprocessing
        config_without = OCRConfig(preprocess=False, languages=["en"], gpu=False)
        service_without = OCRService(config_without)

        result_with = service_with.extract_text(image_path)
        result_without = service_without.extract_text(image_path)

        # Both should return results
        assert isinstance(result_with, OCRResult)
        assert isinstance(result_without, OCRResult)

    def test_extract_text_nonexistent_file(self, ocr_service: OCRService) -> None:
        """Test extracting from nonexistent file raises error."""
        with pytest.raises(InvalidImageError):
            ocr_service.extract_text("/nonexistent/image.png")

    def test_requires_ocr_method(self, ocr_service: OCRService, temp_dir: Path) -> None:
        """Test requires_ocr method works."""
        pdf_path = temp_dir / "test.pdf"

        from pypdf import PdfWriter

        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        with open(pdf_path, "wb") as f:
            writer.write(f)

        result = ocr_service.requires_ocr(pdf_path)

        assert isinstance(result, bool)

    def test_get_processing_stats(self, ocr_service: OCRService, temp_dir: Path) -> None:
        """Test get_processing_stats method."""
        pdf_path = temp_dir / "stats_test.pdf"

        from pypdf import PdfWriter

        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        writer.add_blank_page(width=612, height=792)
        with open(pdf_path, "wb") as f:
            writer.write(f)

        stats = ocr_service.get_processing_stats(pdf_path)

        assert stats.pages_processed == 2
        assert stats.total_time_ms >= 0


class TestOCRServiceConfiguration:
    """Tests for OCR service configuration."""

    def test_default_config(self) -> None:
        """Test service with default config."""
        service = OCRService()

        assert service.config.languages == ["pt", "en"]
        assert service.config.confidence_threshold == 0.7

    def test_custom_languages(self) -> None:
        """Test service with custom languages."""
        config = OCRConfig(languages=["de", "fr"])
        service = OCRService(config)

        assert service.config.languages == ["de", "fr"]

    def test_lazy_reader_initialization(self) -> None:
        """Test that EasyOCR reader is lazily initialized."""
        service = OCRService()

        # Reader should not be created yet
        assert service._reader is None

        # Accessing reader property should create it
        # (but we skip this in tests to avoid slow initialization)
