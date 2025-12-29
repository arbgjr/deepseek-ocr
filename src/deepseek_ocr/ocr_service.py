"""OCR service implementation using EasyOCR."""

import logging
import time
from pathlib import Path
from typing import Any

import easyocr
from PIL import Image
from pdf2image import convert_from_path

from deepseek_ocr.detectors import ScannedPDFDetector
from deepseek_ocr.exceptions import InvalidImageError, LowConfidenceError, OCRError, PDFExtractionError
from deepseek_ocr.models import OCRConfig, OCRResult, ProcessingStats, TextBlock
from deepseek_ocr.preprocessors import ImagePreprocessor, load_image

logger = logging.getLogger(__name__)


class OCRService:
    """OCR service using EasyOCR for text extraction."""

    def __init__(self, config: OCRConfig | None = None) -> None:
        """Initialize the OCR service.

        Args:
            config: OCR configuration. Uses defaults if not provided.
        """
        self.config = config or OCRConfig()
        self._reader: easyocr.Reader | None = None
        self._preprocessor = ImagePreprocessor(
            deskew_enabled=self.config.preprocess,
            denoise_enabled=self.config.preprocess,
            enhance_contrast_enabled=self.config.preprocess,
        )
        self._detector = ScannedPDFDetector()

    @property
    def reader(self) -> easyocr.Reader:
        """Get or create EasyOCR reader (lazy initialization)."""
        if self._reader is None:
            logger.info(
                f"Initializing EasyOCR with languages: {self.config.languages}, "
                f"GPU: {self.config.gpu}"
            )
            self._reader = easyocr.Reader(
                self.config.languages,
                gpu=self.config.gpu,
            )
        return self._reader

    def extract_text(self, image_path: str | Path) -> OCRResult:
        """Extract text from an image file.

        Args:
            image_path: Path to the image file.

        Returns:
            OCRResult with extracted text and metadata.

        Raises:
            InvalidImageError: If image format is not supported.
            LowConfidenceError: If extraction confidence is below threshold.
            OCRError: If extraction fails.
        """
        start_time = time.time()
        path = Path(image_path)

        try:
            # Load and preprocess image
            image = load_image(path)

            if self.config.preprocess:
                image = self._preprocessor.preprocess(image)

            # Run OCR
            results = self._run_ocr(image)

            # Process results
            blocks = self._parse_results(results)
            full_text = self._assemble_text(blocks)
            avg_confidence = self._calculate_average_confidence(blocks)

            processing_time_ms = int((time.time() - start_time) * 1000)

            # Check confidence threshold
            if avg_confidence < self.config.confidence_threshold and full_text.strip():
                logger.warning(
                    f"Low confidence extraction: {avg_confidence:.2f} < {self.config.confidence_threshold}"
                )
                if self.config.confidence_threshold > 0.9:
                    raise LowConfidenceError(
                        f"OCR confidence {avg_confidence:.2f} below threshold {self.config.confidence_threshold}",
                        confidence=avg_confidence,
                        threshold=self.config.confidence_threshold,
                    )

            # Detect language (simple heuristic based on first configured language)
            detected_language = self.config.languages[0] if self.config.languages else "en"

            return OCRResult(
                text=full_text,
                confidence=avg_confidence,
                language_detected=detected_language,
                processing_time_ms=processing_time_ms,
                blocks=blocks,
            )

        except (InvalidImageError, LowConfidenceError):
            raise
        except FileNotFoundError as e:
            raise InvalidImageError(str(e), image_path=str(path)) from e
        except Exception as e:
            raise OCRError(
                f"OCR extraction failed: {e}",
                details={"image_path": str(path), "error": str(e)},
            ) from e

    def extract_from_pdf(self, pdf_path: str | Path) -> list[OCRResult]:
        """Extract text from a PDF file using OCR.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            List of OCRResult, one per page.

        Raises:
            PDFExtractionError: If PDF processing fails.
        """
        path = Path(pdf_path)

        if not path.exists():
            raise PDFExtractionError(f"PDF file not found: {path}", pdf_path=str(path))

        try:
            # Convert PDF pages to images
            logger.info(f"Converting PDF to images: {path}")
            images = convert_from_path(str(path), dpi=300)

            results = []
            for page_num, image in enumerate(images):
                logger.debug(f"Processing page {page_num + 1}/{len(images)}")

                try:
                    result = self._extract_from_image(image, page_num)
                    results.append(result)
                except Exception as e:
                    logger.warning(f"Failed to process page {page_num + 1}: {e}")
                    # Add empty result for failed page
                    results.append(
                        OCRResult(
                            text="",
                            confidence=0.0,
                            language_detected="unknown",
                            processing_time_ms=0,
                            blocks=[],
                        )
                    )

            return results

        except Exception as e:
            raise PDFExtractionError(
                f"PDF extraction failed: {e}",
                pdf_path=str(path),
                details={"error": str(e)},
            ) from e

    def requires_ocr(self, pdf_path: str | Path) -> bool:
        """Check if a PDF requires OCR (is scanned).

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            True if the PDF is scanned and requires OCR.
        """
        return self._detector.requires_ocr(str(pdf_path))

    def get_processing_stats(self, pdf_path: str | Path) -> ProcessingStats:
        """Get processing statistics for a PDF.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            ProcessingStats with analysis results.
        """
        start_time = time.time()

        pages_requiring_ocr = self._detector.get_pages_requiring_ocr(str(pdf_path))
        page_lengths = self._detector.get_page_text_lengths(str(pdf_path))

        total_pages = len(page_lengths)
        pages_ocr_required = len(pages_requiring_ocr)

        processing_time_ms = int((time.time() - start_time) * 1000)

        return ProcessingStats(
            pages_processed=total_pages,
            pages_ocr_required=pages_ocr_required,
            avg_confidence=0.0,  # Not calculated until actual OCR
            total_time_ms=processing_time_ms,
        )

    def _extract_from_image(self, image: Image.Image, page_num: int = 0) -> OCRResult:
        """Extract text from a PIL Image.

        Args:
            image: PIL Image to process.
            page_num: Page number (for logging).

        Returns:
            OCRResult with extracted text.
        """
        start_time = time.time()

        if self.config.preprocess:
            image = self._preprocessor.preprocess(image)

        results = self._run_ocr(image)
        blocks = self._parse_results(results)
        full_text = self._assemble_text(blocks)
        avg_confidence = self._calculate_average_confidence(blocks)

        processing_time_ms = int((time.time() - start_time) * 1000)
        detected_language = self.config.languages[0] if self.config.languages else "en"

        return OCRResult(
            text=full_text,
            confidence=avg_confidence,
            language_detected=detected_language,
            processing_time_ms=processing_time_ms,
            blocks=blocks,
        )

    def _run_ocr(self, image: Image.Image) -> list[Any]:
        """Run EasyOCR on image.

        Args:
            image: PIL Image to process.

        Returns:
            Raw EasyOCR results.
        """
        import numpy as np

        # Convert PIL Image to numpy array
        image_array = np.array(image)

        # Run OCR
        return self.reader.readtext(image_array)

    def _parse_results(self, results: list[Any]) -> list[TextBlock]:
        """Parse EasyOCR results into TextBlock objects.

        Args:
            results: Raw EasyOCR results.

        Returns:
            List of TextBlock objects.
        """
        blocks = []

        for result in results:
            # EasyOCR returns: (bbox, text, confidence)
            bbox, text, confidence = result

            # Convert bbox to simple format [x, y, width, height]
            # EasyOCR bbox is [[x1,y1], [x2,y1], [x2,y2], [x1,y2]]
            x_coords = [point[0] for point in bbox]
            y_coords = [point[1] for point in bbox]

            x = min(x_coords)
            y = min(y_coords)
            width = max(x_coords) - x
            height = max(y_coords) - y

            blocks.append(
                TextBlock(
                    text=text,
                    confidence=confidence,
                    bbox=[x, y, width, height],
                )
            )

        return blocks

    def _assemble_text(self, blocks: list[TextBlock]) -> str:
        """Assemble text blocks into full text.

        Args:
            blocks: List of TextBlock objects.

        Returns:
            Full assembled text.
        """
        if not blocks:
            return ""

        # Sort blocks by vertical position (top to bottom), then horizontal (left to right)
        sorted_blocks = sorted(blocks, key=lambda b: (b.bbox[1] if b.bbox else 0, b.bbox[0] if b.bbox else 0))

        lines = []
        current_line = []
        last_y = None
        line_threshold = 20  # Pixels threshold for same line

        for block in sorted_blocks:
            y = block.bbox[1] if block.bbox else 0

            if last_y is None or abs(y - last_y) <= line_threshold:
                current_line.append(block.text)
            else:
                if current_line:
                    lines.append(" ".join(current_line))
                current_line = [block.text]

            last_y = y

        if current_line:
            lines.append(" ".join(current_line))

        return "\n".join(lines)

    def _calculate_average_confidence(self, blocks: list[TextBlock]) -> float:
        """Calculate average confidence from text blocks.

        Args:
            blocks: List of TextBlock objects.

        Returns:
            Average confidence (0.0 to 1.0).
        """
        if not blocks:
            return 0.0

        total_confidence = sum(block.confidence for block in blocks)
        return total_confidence / len(blocks)
