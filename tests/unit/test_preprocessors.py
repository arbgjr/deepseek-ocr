"""Unit tests for image preprocessors."""

from pathlib import Path

import pytest
from PIL import Image

from deepseek_ocr.preprocessors import ImagePreprocessor, load_image


class TestImagePreprocessor:
    """Tests for ImagePreprocessor class."""

    def test_default_initialization(self) -> None:
        """Test default preprocessor initialization."""
        preprocessor = ImagePreprocessor()

        assert preprocessor.deskew_enabled is True
        assert preprocessor.denoise_enabled is True
        assert preprocessor.enhance_contrast_enabled is True

    def test_custom_initialization(self) -> None:
        """Test custom preprocessor initialization."""
        preprocessor = ImagePreprocessor(
            deskew_enabled=False,
            denoise_enabled=True,
            enhance_contrast_enabled=False,
        )

        assert preprocessor.deskew_enabled is False
        assert preprocessor.denoise_enabled is True
        assert preprocessor.enhance_contrast_enabled is False

    def test_preprocess_returns_image(self) -> None:
        """Test that preprocess returns a PIL Image."""
        preprocessor = ImagePreprocessor()
        image = Image.new("RGB", (100, 100), color="white")

        result = preprocessor.preprocess(image)

        assert isinstance(result, Image.Image)

    def test_preprocess_preserves_content(self) -> None:
        """Test that preprocess doesn't completely destroy the image."""
        preprocessor = ImagePreprocessor()
        image = Image.new("RGB", (200, 200), color="white")

        result = preprocessor.preprocess(image)

        # Image should still exist and have reasonable dimensions
        assert result.width > 0
        assert result.height > 0

    def test_deskew(self) -> None:
        """Test deskew operation."""
        preprocessor = ImagePreprocessor()
        image = Image.new("RGB", (200, 200), color="white")

        result = preprocessor.deskew(image)

        assert isinstance(result, Image.Image)

    def test_denoise(self) -> None:
        """Test denoise operation."""
        preprocessor = ImagePreprocessor()
        image = Image.new("RGB", (200, 200), color="white")

        result = preprocessor.denoise(image)

        assert isinstance(result, Image.Image)
        assert result.size == image.size

    def test_enhance_contrast(self) -> None:
        """Test contrast enhancement."""
        preprocessor = ImagePreprocessor()
        image = Image.new("RGB", (200, 200), color="gray")

        result = preprocessor.enhance_contrast(image)

        assert isinstance(result, Image.Image)
        assert result.size == image.size

    def test_binarize(self) -> None:
        """Test binarization."""
        preprocessor = ImagePreprocessor()
        image = Image.new("L", (100, 100), color=128)  # Gray image

        result = preprocessor.binarize(image, threshold=128)

        assert isinstance(result, Image.Image)

    def test_resize_for_ocr_small_image(self) -> None:
        """Test resize for small images."""
        preprocessor = ImagePreprocessor()
        image = Image.new("RGB", (100, 200), color="white")  # Small height

        result = preprocessor.resize_for_ocr(image, min_height=800)

        assert result.height >= 800

    def test_resize_for_ocr_large_image(self) -> None:
        """Test resize for large images."""
        preprocessor = ImagePreprocessor()
        image = Image.new("RGB", (1000, 5000), color="white")  # Large height

        result = preprocessor.resize_for_ocr(image, max_height=4000)

        assert result.height <= 4000

    def test_resize_for_ocr_normal_image(self) -> None:
        """Test resize for normal-sized images."""
        preprocessor = ImagePreprocessor()
        image = Image.new("RGB", (800, 1000), color="white")

        result = preprocessor.resize_for_ocr(image, min_height=800, max_height=4000)

        # Should remain unchanged
        assert result.height == 1000

    def test_disabled_steps_skipped(self) -> None:
        """Test that disabled preprocessing steps are skipped."""
        preprocessor = ImagePreprocessor(
            deskew_enabled=False,
            denoise_enabled=False,
            enhance_contrast_enabled=False,
        )
        image = Image.new("RGB", (100, 100), color="white")

        result = preprocessor.preprocess(image)

        # Should return essentially the same image
        assert isinstance(result, Image.Image)


class TestLoadImage:
    """Tests for load_image function."""

    def test_load_png_image(self, temp_dir: Path) -> None:
        """Test loading PNG image."""
        image_path = temp_dir / "test.png"
        Image.new("RGB", (100, 100), color="red").save(image_path)

        result = load_image(image_path)

        assert isinstance(result, Image.Image)
        assert result.size == (100, 100)

    def test_load_jpg_image(self, temp_dir: Path) -> None:
        """Test loading JPG image."""
        image_path = temp_dir / "test.jpg"
        Image.new("RGB", (100, 100), color="blue").save(image_path)

        result = load_image(image_path)

        assert isinstance(result, Image.Image)

    def test_load_nonexistent_file(self) -> None:
        """Test loading nonexistent file raises error."""
        with pytest.raises(FileNotFoundError):
            load_image("/nonexistent/path/image.png")

    def test_load_unsupported_format(self, temp_dir: Path) -> None:
        """Test loading unsupported format raises error."""
        # Create a file with unsupported extension
        bad_file = temp_dir / "test.xyz"
        bad_file.write_text("not an image")

        with pytest.raises(ValueError, match="Unsupported image format"):
            load_image(bad_file)

    def test_load_image_accepts_path_object(self, temp_dir: Path) -> None:
        """Test load_image accepts Path objects."""
        image_path = temp_dir / "test.png"
        Image.new("RGB", (50, 50)).save(image_path)

        result = load_image(image_path)  # Path object

        assert isinstance(result, Image.Image)

    def test_load_image_accepts_string(self, temp_dir: Path) -> None:
        """Test load_image accepts string paths."""
        image_path = temp_dir / "test.png"
        Image.new("RGB", (50, 50)).save(image_path)

        result = load_image(str(image_path))  # String

        assert isinstance(result, Image.Image)
