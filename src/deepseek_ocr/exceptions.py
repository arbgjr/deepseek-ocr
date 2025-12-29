"""Custom exceptions for DeepSeek OCR."""


class OCRError(Exception):
    """Base exception for OCR errors."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class LowConfidenceError(OCRError):
    """Raised when OCR confidence is below threshold."""

    def __init__(
        self,
        message: str,
        confidence: float,
        threshold: float,
        details: dict | None = None,
    ) -> None:
        super().__init__(message, details)
        self.confidence = confidence
        self.threshold = threshold


class InvalidImageError(OCRError):
    """Raised when the image format is not supported or image is corrupted."""

    def __init__(
        self,
        message: str,
        image_path: str,
        details: dict | None = None,
    ) -> None:
        super().__init__(message, details)
        self.image_path = image_path


class PDFExtractionError(OCRError):
    """Raised when PDF processing fails."""

    def __init__(
        self,
        message: str,
        pdf_path: str,
        page_number: int | None = None,
        details: dict | None = None,
    ) -> None:
        super().__init__(message, details)
        self.pdf_path = pdf_path
        self.page_number = page_number
