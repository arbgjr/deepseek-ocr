"""DeepSeek OCR - Text extraction from images and scanned PDFs."""

__version__ = "0.1.0"

from deepseek_ocr.models import OCRConfig, OCRResult, ProcessingStats
from deepseek_ocr.protocols import ImageLoaderProtocol, OCRProtocol
from deepseek_ocr.exceptions import (
    InvalidImageError,
    LowConfidenceError,
    OCRError,
    PDFExtractionError,
)
from deepseek_ocr.ocr_service import OCRService
from deepseek_ocr.detectors import ScannedPDFDetector
from deepseek_ocr.preprocessors import ImagePreprocessor

__all__ = [
    # Models
    "OCRConfig",
    "OCRResult",
    "ProcessingStats",
    # Protocols
    "OCRProtocol",
    "ImageLoaderProtocol",
    # Exceptions
    "OCRError",
    "LowConfidenceError",
    "InvalidImageError",
    "PDFExtractionError",
    # Services
    "OCRService",
    "ScannedPDFDetector",
    "ImagePreprocessor",
]
