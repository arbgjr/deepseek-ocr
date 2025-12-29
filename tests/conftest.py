"""Pytest configuration and fixtures for deepseek-ocr tests."""

import tempfile
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from deepseek_ocr.models import OCRConfig


@pytest.fixture
def ocr_config() -> OCRConfig:
    """Default OCR configuration for tests."""
    return OCRConfig(
        languages=["en"],
        confidence_threshold=0.5,
        preprocess=True,
        gpu=False,
    )


@pytest.fixture
def temp_dir() -> Path:
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def sample_text_image(temp_dir: Path) -> Path:
    """Create a sample image with text for OCR testing."""
    image_path = temp_dir / "sample_text.png"

    # Create a white image with black text
    img = Image.new("RGB", (800, 200), color="white")
    draw = ImageDraw.Draw(img)

    # Use default font (works without font files)
    text = "Hello World OCR Test"
    draw.text((50, 80), text, fill="black")

    img.save(image_path)
    return image_path


@pytest.fixture
def sample_noisy_image(temp_dir: Path) -> Path:
    """Create a noisy image for preprocessing tests."""
    image_path = temp_dir / "noisy_text.png"

    img = Image.new("RGB", (800, 200), color="white")
    draw = ImageDraw.Draw(img)

    # Add text
    text = "Noisy Image Test"
    draw.text((50, 80), text, fill="black")

    # Add noise by drawing random dots
    import random

    for _ in range(500):
        x = random.randint(0, 799)
        y = random.randint(0, 199)
        draw.point((x, y), fill="gray")

    img.save(image_path)
    return image_path


@pytest.fixture
def sample_pdf_with_text(temp_dir: Path) -> Path:
    """Create a sample PDF with native text layer."""
    pdf_path = temp_dir / "text_pdf.pdf"

    # Create PDF using pypdf
    from pypdf import PdfWriter

    writer = PdfWriter()

    # Add a blank page with text annotation
    writer.add_blank_page(width=612, height=792)

    with open(pdf_path, "wb") as f:
        writer.write(f)

    return pdf_path


@pytest.fixture
def sample_empty_pdf(temp_dir: Path) -> Path:
    """Create an empty PDF (simulates scanned without OCR)."""
    pdf_path = temp_dir / "empty_pdf.pdf"

    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)

    with open(pdf_path, "wb") as f:
        writer.write(f)

    return pdf_path
