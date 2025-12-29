"""Data models for DeepSeek OCR."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class OCRConfig:
    """Configuration for OCR processing."""

    languages: list[str] = field(default_factory=lambda: ["pt", "en"])
    confidence_threshold: float = 0.7
    preprocess: bool = True
    gpu: bool = False
    detail: int = 1  # 0 = simple output, 1 = detailed output with bboxes


@dataclass
class TextBlock:
    """Represents a block of text extracted from an image."""

    text: str
    confidence: float
    bbox: list[list[int]] | None = None  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]


@dataclass
class OCRResult:
    """Result of OCR text extraction."""

    text: str
    confidence: float
    language_detected: str
    processing_time_ms: float
    blocks: list[TextBlock] = field(default_factory=list)
    page_number: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "text": self.text,
            "confidence": self.confidence,
            "language_detected": self.language_detected,
            "processing_time_ms": self.processing_time_ms,
            "blocks": [
                {"text": b.text, "confidence": b.confidence, "bbox": b.bbox}
                for b in self.blocks
            ],
            "page_number": self.page_number,
        }


@dataclass
class ProcessingStats:
    """Statistics for PDF processing."""

    pages_processed: int
    pages_ocr_required: int
    avg_confidence: float
    total_time_ms: float
    results: list[OCRResult] = field(default_factory=list)

    @property
    def ocr_ratio(self) -> float:
        """Ratio of pages that required OCR."""
        if self.pages_processed == 0:
            return 0.0
        return self.pages_ocr_required / self.pages_processed

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "pages_processed": self.pages_processed,
            "pages_ocr_required": self.pages_ocr_required,
            "avg_confidence": self.avg_confidence,
            "total_time_ms": self.total_time_ms,
            "ocr_ratio": self.ocr_ratio,
        }
