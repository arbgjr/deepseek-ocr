"""Image preprocessing utilities for OCR optimization."""

import logging
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

logger = logging.getLogger(__name__)


class ImagePreprocessor:
    """Preprocesses images to improve OCR accuracy."""

    def __init__(
        self,
        deskew_enabled: bool = True,
        denoise_enabled: bool = True,
        enhance_contrast_enabled: bool = True,
    ) -> None:
        """Initialize the preprocessor.

        Args:
            deskew_enabled: Whether to correct image rotation.
            denoise_enabled: Whether to remove noise artifacts.
            enhance_contrast_enabled: Whether to improve text visibility.
        """
        self.deskew_enabled = deskew_enabled
        self.denoise_enabled = denoise_enabled
        self.enhance_contrast_enabled = enhance_contrast_enabled

    def preprocess(self, image: Image.Image) -> Image.Image:
        """Apply all enabled preprocessing steps.

        Args:
            image: PIL Image to preprocess.

        Returns:
            Preprocessed PIL Image.
        """
        result = image.copy()

        # Convert to RGB if necessary
        if result.mode not in ("RGB", "L"):
            result = result.convert("RGB")

        if self.deskew_enabled:
            result = self.deskew(result)

        if self.denoise_enabled:
            result = self.denoise(result)

        if self.enhance_contrast_enabled:
            result = self.enhance_contrast(result)

        return result

    def deskew(self, image: Image.Image) -> Image.Image:
        """Correct image rotation/skew.

        Uses Hough transform approximation to detect dominant angle
        and rotates to correct alignment.

        Args:
            image: PIL Image to deskew.

        Returns:
            Deskewed PIL Image.
        """
        try:
            # Convert to grayscale for analysis
            gray = image.convert("L")
            arr = np.array(gray)

            # Simple deskew using variance of horizontal projections
            # Try small angle adjustments and pick the one with highest variance
            best_angle = 0.0
            best_variance = 0.0

            for angle in np.arange(-5, 5, 0.5):
                rotated = image.rotate(angle, expand=False, fillcolor="white")
                gray_rotated = rotated.convert("L")
                arr_rotated = np.array(gray_rotated)

                # Calculate horizontal projection variance
                projection = np.sum(arr_rotated, axis=1)
                variance = np.var(projection)

                if variance > best_variance:
                    best_variance = variance
                    best_angle = angle

            if abs(best_angle) > 0.1:
                logger.debug(f"Deskewing image by {best_angle:.1f} degrees")
                return image.rotate(best_angle, expand=True, fillcolor="white")

            return image

        except Exception as e:
            logger.warning(f"Deskew failed, returning original: {e}")
            return image

    def denoise(self, image: Image.Image) -> Image.Image:
        """Remove noise artifacts from image.

        Applies median filter to reduce noise while preserving edges.

        Args:
            image: PIL Image to denoise.

        Returns:
            Denoised PIL Image.
        """
        try:
            # Apply median filter for noise reduction
            denoised = image.filter(ImageFilter.MedianFilter(size=3))

            # Optional: Apply slight Gaussian blur for very noisy images
            # This is conservative to avoid losing text clarity
            return denoised

        except Exception as e:
            logger.warning(f"Denoise failed, returning original: {e}")
            return image

    def enhance_contrast(self, image: Image.Image) -> Image.Image:
        """Improve text visibility by enhancing contrast.

        Args:
            image: PIL Image to enhance.

        Returns:
            Contrast-enhanced PIL Image.
        """
        try:
            # Enhance contrast
            enhancer = ImageEnhance.Contrast(image)
            enhanced = enhancer.enhance(1.5)

            # Enhance sharpness
            sharpener = ImageEnhance.Sharpness(enhanced)
            sharpened = sharpener.enhance(1.2)

            return sharpened

        except Exception as e:
            logger.warning(f"Contrast enhancement failed, returning original: {e}")
            return image

    def binarize(self, image: Image.Image, threshold: int = 128) -> Image.Image:
        """Convert image to binary (black and white).

        Useful for very low quality scans.

        Args:
            image: PIL Image to binarize.
            threshold: Pixel value threshold (0-255).

        Returns:
            Binarized PIL Image.
        """
        try:
            gray = image.convert("L")
            return gray.point(lambda x: 255 if x > threshold else 0, mode="1")

        except Exception as e:
            logger.warning(f"Binarization failed, returning original: {e}")
            return image

    def resize_for_ocr(
        self, image: Image.Image, min_height: int = 800, max_height: int = 4000
    ) -> Image.Image:
        """Resize image to optimal dimensions for OCR.

        Args:
            image: PIL Image to resize.
            min_height: Minimum height in pixels.
            max_height: Maximum height in pixels.

        Returns:
            Resized PIL Image.
        """
        try:
            width, height = image.size

            if height < min_height:
                # Scale up
                scale = min_height / height
                new_size = (int(width * scale), min_height)
                return image.resize(new_size, Image.Resampling.LANCZOS)

            elif height > max_height:
                # Scale down
                scale = max_height / height
                new_size = (int(width * scale), max_height)
                return image.resize(new_size, Image.Resampling.LANCZOS)

            return image

        except Exception as e:
            logger.warning(f"Resize failed, returning original: {e}")
            return image


def load_image(path: str | Path) -> Image.Image:
    """Load an image from file path.

    Args:
        path: Path to image file.

    Returns:
        PIL Image.

    Raises:
        FileNotFoundError: If image file doesn't exist.
        ValueError: If image format is not supported.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")

    supported_formats = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".gif", ".webp"}
    if path.suffix.lower() not in supported_formats:
        raise ValueError(
            f"Unsupported image format: {path.suffix}. "
            f"Supported formats: {supported_formats}"
        )

    return Image.open(path)
