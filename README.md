# deepseek-ocr

Text extraction from images and scanned PDFs using EasyOCR.

## Features

- **Scanned PDF Detection**: Automatically detect if a PDF requires OCR
- **Image Preprocessing**: Deskew, denoise, and contrast enhancement
- **Multi-language Support**: Portuguese and English by default
- **Confidence Scoring**: Per-block and overall confidence metrics
- **GPU Acceleration**: Optional CUDA support for faster processing

## Installation

```bash
pip install deepseek-ocr
```

Or install from GitHub:

```bash
pip install git+https://github.com/arbgjr/deepseek-ocr.git@main
```

### System Dependencies

For PDF to image conversion, install Poppler:

```bash
# Ubuntu/Debian
sudo apt-get install poppler-utils

# macOS
brew install poppler

# Windows
# Download from: https://github.com/oschwartz10612/poppler-windows/releases
```

## Quick Start

### Basic OCR from Image

```python
from deepseek_ocr import OCRService, OCRConfig

# Create service with default config
service = OCRService()

# Extract text from image
result = service.extract_text("document.png")

print(f"Text: {result.text}")
print(f"Confidence: {result.confidence:.2%}")
print(f"Processing time: {result.processing_time_ms}ms")
```

### Check if PDF Needs OCR

```python
from deepseek_ocr import OCRService

service = OCRService()

if service.requires_ocr("document.pdf"):
    print("PDF is scanned - OCR required")
    results = service.extract_from_pdf("document.pdf")
    for page_num, result in enumerate(results):
        print(f"Page {page_num + 1}: {result.text[:100]}...")
else:
    print("PDF has native text - use standard extraction")
```

### Custom Configuration

```python
from deepseek_ocr import OCRService, OCRConfig

config = OCRConfig(
    languages=["pt", "en", "es"],  # Portuguese, English, Spanish
    confidence_threshold=0.8,       # Minimum confidence to accept
    preprocess=True,                # Enable image preprocessing
    gpu=True,                       # Use GPU acceleration
)

service = OCRService(config)
result = service.extract_text("scan.jpg")
```

### Processing Statistics

```python
from deepseek_ocr import OCRService

service = OCRService()
stats = service.get_processing_stats("large_document.pdf")

print(f"Total pages: {stats.pages_processed}")
print(f"Pages needing OCR: {stats.pages_ocr_required}")
print(f"Analysis time: {stats.total_time_ms}ms")
```

## API Reference

### OCRConfig

Configuration options for OCR processing.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `languages` | `list[str]` | `["pt", "en"]` | Languages for OCR |
| `confidence_threshold` | `float` | `0.7` | Minimum confidence (0-1) |
| `preprocess` | `bool` | `True` | Enable preprocessing |
| `gpu` | `bool` | `False` | Use GPU acceleration |

### OCRResult

Result of OCR extraction.

| Field | Type | Description |
|-------|------|-------------|
| `text` | `str` | Extracted text |
| `confidence` | `float` | Average confidence (0-1) |
| `language_detected` | `str` | Detected language |
| `processing_time_ms` | `int` | Processing time in ms |
| `blocks` | `list[TextBlock]` | Individual text blocks |

### OCRService Methods

| Method | Description |
|--------|-------------|
| `extract_text(image_path)` | Extract text from image file |
| `extract_from_pdf(pdf_path)` | Extract text from PDF (all pages) |
| `requires_ocr(pdf_path)` | Check if PDF needs OCR |
| `get_processing_stats(pdf_path)` | Get PDF processing statistics |

## Exceptions

| Exception | Description |
|-----------|-------------|
| `OCRError` | Base exception for OCR errors |
| `LowConfidenceError` | Confidence below threshold |
| `InvalidImageError` | Unsupported image format |
| `PDFExtractionError` | PDF processing failure |

## Image Preprocessing

The `ImagePreprocessor` class provides:

- **Deskew**: Correct image rotation
- **Denoise**: Remove noise artifacts
- **Enhance Contrast**: Improve text visibility
- **Binarize**: Convert to black/white
- **Resize**: Optimize dimensions for OCR

```python
from deepseek_ocr.preprocessors import ImagePreprocessor
from PIL import Image

preprocessor = ImagePreprocessor(
    deskew_enabled=True,
    denoise_enabled=True,
    enhance_contrast_enabled=True,
)

image = Image.open("noisy_scan.png")
processed = preprocessor.preprocess(image)
processed.save("cleaned_scan.png")
```

## Development

```bash
# Clone repository
git clone https://github.com/arbgjr/deepseek-ocr.git
cd deepseek-ocr

# Install development dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Run tests with coverage
pytest --cov=deepseek_ocr --cov-report=html

# Type checking
mypy src/

# Linting
ruff check src/
```

## License

MIT License
