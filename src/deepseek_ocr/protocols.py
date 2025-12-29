"""Protocol definitions for DeepSeek OCR."""

from typing import Protocol

from deepseek_ocr.models import OCRResult, ProcessingStats


class OCRProtocol(Protocol):
    """Protocol for OCR service implementations."""

    async def extract_text(self, image_path: str) -> OCRResult:
        """Extract text from an image file.

        Args:
            image_path: Path to the image file.

        Returns:
            OCRResult with extracted text and metadata.
        """
        ...

    async def extract_from_pdf(self, pdf_path: str) -> ProcessingStats:
        """Extract text from a PDF file using OCR.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            ProcessingStats with results for all pages.
        """
        ...

    def requires_ocr(self, pdf_path: str) -> bool:
        """Check if a PDF requires OCR (is scanned).

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            True if the PDF is scanned and requires OCR.
        """
        ...


class ImageLoaderProtocol(Protocol):
    """Protocol for image loading implementations."""

    def load_image(self, image_path: str) -> bytes:
        """Load an image from disk.

        Args:
            image_path: Path to the image file.

        Returns:
            Image data as bytes.
        """
        ...

    def convert_pdf_to_images(self, pdf_path: str) -> list[str]:
        """Convert PDF pages to individual images.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            List of paths to temporary image files.
        """
        ...
